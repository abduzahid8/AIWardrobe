import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  MIN_SAFETY_FLOOR,
  parseCliArgs,
  upsertCatalogBatches,
  deactivateStaleForSource,
  findBrandCoverage,
  resolveZeroAuthTargets,
  resolveThreeTierTargets,
  runSync,
} from '../sync.mjs';

function makeMockSupabaseClient(deactivatedIds = ['old-1', 'old-2']) {
  const upsertCalls = [];
  const updateCalls = [];

  const client = {
    from(table) {
      assert.equal(table, 'shop_catalog');
      return {
        async upsert(batch, opts) {
          upsertCalls.push({ batch, opts });
          return { error: null };
        },
        update(payload) {
          const filters = [];
          const chain = {
            eq(col, val) {
              filters.push(['eq', col, val]);
              return chain;
            },
            lt(col, val) {
              filters.push(['lt', col, val]);
              return chain;
            },
            async select(cols) {
              updateCalls.push({ payload, filters, cols });
              return { data: deactivatedIds.map((id) => ({ id })), error: null };
            },
          };
          return chain;
        },
      };
    },
  };

  return { client, upsertCalls, updateCalls };
}

function makeRows(count, source = 'affiliate_awin') {
  return Array.from({ length: count }, (_, idx) => ({
    id: `${source}-item-${idx + 1}`,
    brand: 'SampleBrand',
    name: `Merino Sweater ${idx + 1}`,
    price: 120 + idx,
    currency: 'USD',
    category: 'tops',
    garment_type: 'upper_body',
    gender: 'unisex',
    description: 'Fine merino knit',
    image_url: `https://cdn.example.com/item-${idx + 1}.jpg`,
    source,
    source_url: `https://example.com/products/item-${idx + 1}`,
    external_id: `EXT-${idx + 1}`,
    is_active: true,
    sort_order: idx * 10,
    last_seen_at: '2026-12-05T12:00:00.000Z',
    updated_at: '2026-12-05T12:00:00.000Z',
  }));
}

test('parseCliArgs defaults to --dry-run and safely overrides --apply when --dry-run is passed', () => {
  const def = parseCliArgs([]);
  assert.equal(def.dryRun, true);
  assert.equal(def.apply, false);
  assert.equal(def.deactivateStale, false);

  const applyArgs = parseCliArgs([
    '--apply',
    '--deactivate-stale',
    '--brand',
    'kith,buckmason',
    '--brand-filter',
    'Loro Piana,Ralph Lauren',
    '--collection',
    'loro-piana-man,ralph-lauren',
    '--zero-auth',
    '--pull-brands',
    'Loro Piana,Massimo Dutti',
    '--find-brand',
    'Massimo Dutti',
    '--max-per-brand',
    '40',
  ]);
  assert.equal(applyArgs.dryRun, false);
  assert.equal(applyArgs.apply, true);
  assert.equal(applyArgs.deactivateStale, true);
  assert.deepEqual(applyArgs.brands, ['kith', 'buckmason']);
  assert.deepEqual(applyArgs.brandFilter, ['Loro Piana', 'Ralph Lauren']);
  assert.deepEqual(applyArgs.collections, ['loro-piana-man', 'ralph-lauren']);
  assert.equal(applyArgs.zeroAuth, true);
  assert.deepEqual(applyArgs.pullBrands, ['Loro Piana', 'Massimo Dutti']);
  assert.equal(applyArgs.findBrand, 'Massimo Dutti');
  assert.equal(applyArgs.maxPerBrand, 40);

  const safeOverride = parseCliArgs(['--apply', '--dry-run']);
  assert.equal(safeOverride.dryRun, true);

  const threeTierArgs = parseCliArgs([
    '--import-file',
    'data/shop_catalog_zara_new_2026.json',
    '--hub-preset',
    'zalando',
    '--include-inactive',
    '--strict-zero-auth',
    '--channel',
    'local_repo',
  ]);
  assert.equal(threeTierArgs.importFile, 'data/shop_catalog_zara_new_2026.json');
  assert.equal(threeTierArgs.hubPreset, 'zalando');
  assert.equal(threeTierArgs.includeInactive, true);
  assert.equal(threeTierArgs.strictZeroAuth, true);
  assert.equal(threeTierArgs.channel, 'local_repo');
});

test('upsertCatalogBatches splits rows into batches of 100 on id conflict', async () => {
  const { client, upsertCalls } = makeMockSupabaseClient();
  const rows = makeRows(250);
  const count = await upsertCatalogBatches(client, rows);
  assert.equal(count, 250);
  assert.equal(upsertCalls.length, 3);
  assert.equal(upsertCalls[0].batch.length, 100);
  assert.equal(upsertCalls[1].batch.length, 100);
  assert.equal(upsertCalls[2].batch.length, 50);
  assert.deepEqual(upsertCalls[0].opts, { onConflict: 'id' });
});

test('deactivateStaleForSource enforces MIN_SAFETY_FLOOR = 5 before marking rows inactive', async () => {
  assert.equal(MIN_SAFETY_FLOOR, 5);
  const { client, updateCalls } = makeMockSupabaseClient(['stale-a', 'stale-b']);

  // Below floor (4 < 5): must skip deactivation
  const below = await deactivateStaleForSource(client, 'shopify_kith', 4, '2026-12-05T12:00:00.000Z');
  assert.equal(below.skipped, true);
  assert.equal(below.reason, 'below_safety_floor');
  assert.equal(below.deactivated, 0);
  assert.equal(updateCalls.length, 0);

  // At floor (5 >= 5): must deactivate scoped to source
  const atFloor = await deactivateStaleForSource(client, 'shopify_kith', 5, '2026-12-05T12:00:00.000Z');
  assert.equal(atFloor.skipped, false);
  assert.equal(atFloor.deactivated, 2);
  assert.equal(updateCalls.length, 1);
  assert.equal(updateCalls[0].payload.is_active, false);
  assert.deepEqual(updateCalls[0].filters.slice(0, 2), [
    ['eq', 'source', 'shopify_kith'],
    ['eq', 'is_active', true],
  ]);
});

test('runSync defaults to dry-run, writes report artifacts, and enforces safety floor on --apply', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'catalog-hub-sync-test-'));
  try {
    const csvPath = path.join(tmpDir, 'awin-sample.csv');
    const outDry = path.join(tmpDir, 'out-dry');
    const outApplySmall = path.join(tmpDir, 'out-apply-small');
    const outApplyFull = path.join(tmpDir, 'out-apply-full');

    const csvHeader =
      'aw_product_id,product_name,brand_name,search_price,currency,merchant_image_url,aw_deep_link,merchant_category,gender';
    const csvLines = [1, 2, 3, 4, 5].map(
      (i) =>
        `ID-${i},Cotton Oxford Shirt ${i},Sunspel,${110 + i}.00,GBP,https://cdn.example.com/shirt-${i}.jpg,https://www.awin1.com/cread.php?id=${i},Shirts,Mens`
    );
    fs.writeFileSync(csvPath, [csvHeader, ...csvLines].join('\n'));

    // 1. Default dry-run without Supabase env vars
    const dryReport = await runSync({
      network: 'awin',
      feedFile: csvPath,
      source: 'affiliate_awin_test',
      outDir: outDry,
    });
    assert.equal(dryReport.dryRun, true);
    assert.equal(dryReport.apply, false);
    assert.equal(dryReport.totalRows, 5);
    assert.equal(dryReport.totalUpserted, 0);
    assert.ok(fs.existsSync(path.join(outDry, 'sync_report.json')));
    assert.ok(fs.existsSync(path.join(outDry, 'affiliate_awin_test.json')));

    // 2. --apply with maxPerBrand=4 (< MIN_SAFETY_FLOOR) must NOT deactivate stale rows
    const mockSmall = makeMockSupabaseClient(['stale-1']);
    const smallReport = await runSync({
      network: 'awin',
      feedFile: csvPath,
      source: 'affiliate_awin_test',
      maxPerBrand: 4,
      outDir: outApplySmall,
      apply: true,
      dryRun: false,
      deactivateStale: true,
      supabaseClient: mockSmall.client,
    });
    assert.equal(smallReport.apply, true);
    assert.equal(smallReport.totalRows, 4);
    assert.equal(smallReport.totalUpserted, 4);
    assert.equal(smallReport.totalDeactivated, 0);
    assert.equal(mockSmall.updateCalls.length, 0);

    // 3. --apply with 5 rows (>= MIN_SAFETY_FLOOR) deactivates stale rows
    const mockFull = makeMockSupabaseClient(['stale-1', 'stale-2']);
    const fullReport = await runSync({
      network: 'awin',
      feedFile: csvPath,
      source: 'affiliate_awin_test',
      maxPerBrand: 5,
      outDir: outApplyFull,
      apply: true,
      dryRun: false,
      deactivateStale: true,
      supabaseClient: mockFull.client,
    });
    assert.equal(fullReport.totalRows, 5);
    assert.equal(fullReport.totalUpserted, 5);
    assert.equal(fullReport.totalDeactivated, 2);
    assert.equal(mockFull.updateCalls.length, 1);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('resolveZeroAuthTargets and runSync({ zeroAuth: true, pullBrands }) handle direct, open hub, and honest no_zero_auth_source', async () => {
  const realRegistry = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'data/catalog_hub/brands.registry.json'), 'utf8')
  );
  const resolved = resolveZeroAuthTargets(realRegistry, ['AMI Paris', 'Loro Piana', 'Massimo Dutti']);
  assert.equal(resolved.directCount, 1);
  assert.equal(resolved.hubCount, 1);
  assert.equal(resolved.unavailableCount, 1);
  assert.equal(resolved.targets[0].mode, 'direct');
  assert.equal(resolved.targets[0].brand.slug, 'ami-paris');
  assert.equal(resolved.targets[1].mode, 'zero_auth_hub');
  assert.ok(resolved.targets[1].hubTargets.length >= 1);
  assert.equal(resolved.targets[2].mode, 'no_zero_auth_source');
  assert.ok(resolved.targets[2].localFallbackFiles.includes('data/shop_catalog_massimo_dutti.json'));

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'catalog-hub-zero-auth-test-'));
  try {
    const mockRegPath = path.join(tmpDir, 'brands.registry.json');
    const outDir = path.join(tmpDir, 'out');
    fs.writeFileSync(
      mockRegPath,
      JSON.stringify({
        schemaVersion: 1,
        updatedAt: '2026-12-05T12:00:00.000Z',
        brands: [
          {
            slug: 'ami-paris',
            name: 'AMI Paris',
            tier: 'contemporary',
            region: 'france',
            channel: 'shopify_json',
            status: 'live_verified',
            baseUrl: 'https://www.amiparis.com',
            currency: 'EUR',
            defaultGender: 'unisex',
            isMultiBrandHub: false,
            carriedByHubs: [],
          },
          {
            slug: 'base-blu',
            name: 'Base Blu',
            tier: 'luxury_hub',
            region: 'italy',
            channel: 'shopify_json',
            status: 'live_verified',
            baseUrl: 'https://www.baseblu.com',
            currency: 'EUR',
            defaultGender: 'unisex',
            isMultiBrandHub: true,
            verifiedDesignerCollections: { 'loro-piana': 'loro-piana-man' },
            carriedByHubs: [],
          },
          {
            slug: 'loro-piana',
            name: 'Loro Piana',
            tier: 'luxury_hub',
            region: 'italy',
            channel: 'affiliate_rakuten',
            status: 'blocked_direct_use_affiliate',
            baseUrl: 'https://us.loropiana.com',
            currency: null,
            defaultGender: 'unisex',
            openZeroAuthHubs: [
              { hubSlug: 'base-blu', collectionHandle: 'loro-piana-man', verifiedSampleCount: 3, sampleCurrency: 'EUR' },
            ],
            carriedByHubs: ['base-blu'],
          },
          {
            slug: 'massimo-dutti',
            name: 'Massimo Dutti',
            tier: 'high_street',
            region: 'spain',
            channel: 'affiliate_admitad',
            status: 'blocked_direct_use_affiliate',
            baseUrl: 'https://www.massimodutti.com',
            currency: null,
            defaultGender: 'unisex',
            openZeroAuthHubs: [],
            carriedByHubs: [],
          },
        ],
      })
    );

    const report = await runSync({
      registry: mockRegPath,
      zeroAuth: true,
      pullBrands: ['AMI Paris', 'Loro Piana', 'Massimo Dutti'],
      maxPerBrand: 5,
      outDir,
      dryRun: true,
      fetchOptions: {
        delayMs: 0,
        fetch: async (url) => {
          if (url.includes('amiparis.com/collections.json')) {
            return new Response(JSON.stringify({ collections: [] }), { status: 200 });
          }
          if (url.includes('amiparis.com/products.json')) {
            return new Response(
              JSON.stringify({
                products: [
                  {
                    id: 11,
                    handle: 'ami-tee',
                    title: 'Ami de Coeur T-Shirt',
                    vendor: 'AMI Paris',
                    product_type: 'T-Shirts',
                    tags: ['unisex'],
                    images: [{ src: 'https://cdn.shopify.com/s/files/1/ami.jpg' }],
                    variants: [{ id: 111, price: '150.00', available: true }],
                  },
                ],
              }),
              { status: 200 }
            );
          }
          if (url.includes('baseblu.com/collections/loro-piana-man/products.json')) {
            return new Response(
              JSON.stringify({
                products: [
                  {
                    id: 21,
                    handle: 'lp-polo',
                    title: 'Cashmere Silk Polo',
                    vendor: 'Loro Piana',
                    product_type: 'Polos',
                    tags: ['menswear'],
                    images: [{ src: 'https://cdn.shopify.com/s/files/1/lp.jpg' }],
                    variants: [{ id: 211, price: '1150.00', available: true }],
                  },
                  {
                    id: 22,
                    handle: 'other-brand',
                    title: 'Other Jacket',
                    vendor: 'Other Brand',
                    product_type: 'Jackets',
                    tags: ['menswear'],
                    images: [{ src: 'https://cdn.shopify.com/s/files/1/other.jpg' }],
                    variants: [{ id: 222, price: '500.00', available: true }],
                  },
                ],
              }),
              { status: 200 }
            );
          }
          return new Response('Not found', { status: 404 });
        },
      },
    });

    assert.equal(report.dryRun, true);
    assert.equal(report.brandsProcessed, 3);
    assert.equal(report.totalRows, 2);

    const bySlug = Object.fromEntries(report.brands.map((b) => [b.slug, b]));
    assert.equal(bySlug['ami-paris'].status, 'ok');
    assert.equal(bySlug['ami-paris'].rowCount, 1);
    assert.equal(bySlug['loro-piana'].status, 'ok');
    assert.equal(bySlug['loro-piana'].rowCount, 1);
    assert.equal(bySlug['loro-piana'].skips.brand_filtered, 1);
    assert.equal(bySlug['massimo-dutti'].status, 'no_zero_auth_source');
    assert.equal(bySlug['massimo-dutti'].rowCount, 0);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('resolveThreeTierTargets and runSync support 3-tier fallback (Tier A -> Tier B -> Tier C), --import-file, --hub-preset, --channel local_repo, and --strict-zero-auth', async () => {
  const realRegistry = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'data/catalog_hub/brands.registry.json'), 'utf8')
  );
  const threeTier = resolveThreeTierTargets(realRegistry, ['Louis Vuitton', 'Massimo Dutti', 'Hermès']);
  assert.equal(threeTier.tierACount, 2);
  assert.equal(threeTier.tierBCount, 1);
  assert.equal(threeTier.tierCCount, 0);
  assert.equal(threeTier.targets[0].mode, 'tier_a_hub');
  assert.equal(threeTier.targets[1].mode, 'tier_b_local_repo');
  assert.equal(threeTier.targets[2].mode, 'tier_a_hub');
  assert.ok(threeTier.targets[2].tierA.brandFilter.some((t) => /hermes|hermès/i.test(t)));

  const strict = resolveThreeTierTargets(realRegistry, ['Massimo Dutti'], { strictZeroAuth: true });
  assert.equal(strict.tierACount, 0);
  assert.equal(strict.tierBCount, 0);
  assert.equal(strict.tierCCount, 1);
  assert.equal(strict.targets[0].mode, 'tier_c_affiliate_or_import');

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'catalog-hub-3tier-test-'));
  try {
    const localJsonPath = path.join(tmpDir, 'local_md.json');
    fs.writeFileSync(
      localJsonPath,
      JSON.stringify([
        {
          id: 'md-1',
          name: 'Wool Blend Coat',
          brand: 'Massimo Dutti',
          price: 299,
          currency: 'USD',
          image_url: 'https://static.massimodutti.net/coat.jpg',
          source_url: 'https://www.massimodutti.com/coat',
          category: 'Outerwear',
        },
      ])
    );

    const mockRegPath = path.join(tmpDir, 'brands.registry.json');
    fs.writeFileSync(
      mockRegPath,
      JSON.stringify({
        schemaVersion: 1,
        updatedAt: '2026-12-05T15:00:00.000Z',
        brands: [
          {
            slug: 'qoo-online',
            name: 'Qoo Online',
            tier: 'luxury_hub',
            region: 'japan',
            channel: 'shopify_json',
            status: 'live_verified',
            baseUrl: 'https://www.qoo-online.com',
            currency: 'JPY',
            defaultGender: 'womenswear',
            isMultiBrandHub: true,
            verifiedDesignerCollections: { hermes: 'hermes-clothing' },
            carriedByHubs: [],
          },
          {
            slug: 'hermes',
            name: 'Hermès',
            tier: 'ultra_luxury',
            region: 'france',
            channel: 'affiliate_rakuten',
            status: 'blocked_direct_use_affiliate',
            baseUrl: 'https://www.hermes.com',
            currency: null,
            defaultGender: 'unisex',
            openZeroAuthHubs: [{ hubSlug: 'qoo-online', collectionHandle: 'hermes-clothing' }],
            localCatalogFiles: [],
            carriedByHubs: ['fashionphile'],
          },
          {
            slug: 'hugo-boss',
            name: 'HUGO BOSS',
            tier: 'menswear_tailoring',
            region: 'germany',
            channel: 'affiliate_awin',
            status: 'blocked_direct_use_affiliate',
            baseUrl: 'https://www.hugoboss.com',
            currency: null,
            defaultGender: 'menswear',
            openZeroAuthHubs: [{ hubSlug: 'qoo-online', collectionHandle: 'boss-blocked' }],
            localCatalogFiles: [localJsonPath],
            carriedByHubs: ['zalando'],
          },
          {
            slug: 'chanel',
            name: 'Chanel',
            tier: 'ultra_luxury',
            region: 'france',
            channel: 'affiliate_rakuten',
            status: 'blocked_direct_use_affiliate',
            baseUrl: 'https://www.chanel.com',
            currency: null,
            defaultGender: 'womenswear',
            openZeroAuthHubs: [],
            localCatalogFiles: [],
            carriedByHubs: ['fashionphile', 'farfetch-pre-owned'],
          },
        ],
      })
    );

    // 1. Tier A (Hermès via qoo-online) + Tier A->B fallback (HUGO BOSS blocked -> localJsonPath) + Tier C (Chanel)
    const threeTierReport = await runSync({
      registry: mockRegPath,
      pullBrands: ['Hermès', 'HUGO BOSS', 'Chanel'],
      maxPerBrand: 5,
      dryRun: true,
      fetchOptions: {
        delayMs: 0,
        fetch: async (url) => {
          if (url.includes('/collections/hermes-clothing/products.json')) {
            return new Response(
              JSON.stringify({
                products: [
                  {
                    id: 901,
                    handle: 'h-silk-shirt',
                    title: 'Hermes Silk Shirt',
                    vendor: 'HERMES',
                    product_type: 'Shirts',
                    tags: ['womenswear'],
                    images: [{ src: 'https://cdn.shopify.com/s/files/1/hermes.jpg' }],
                    variants: [{ id: 9011, price: '160200', available: true }],
                  },
                ],
              }),
              { status: 200 }
            );
          }
          return new Response('Rate limit', { status: 429 });
        },
      },
    });
    const bySlug = Object.fromEntries(threeTierReport.brands.map((b) => [b.slug, b]));
    assert.equal(bySlug.hermes.status, 'ok');
    assert.equal(bySlug.hermes.rowCount, 1);
    assert.equal(bySlug['hugo-boss'].status, 'ok');
    assert.equal(bySlug['hugo-boss'].channel, 'local_repo');
    assert.equal(bySlug['hugo-boss'].rowCount, 1);
    assert.equal(bySlug.chanel.status, 'tier_c_affiliate_or_import_required');
    assert.equal(bySlug.chanel.rowCount, 0);

    // 2. --strict-zero-auth disables Tier B fallback
    const strictReport = await runSync({
      registry: mockRegPath,
      pullBrands: ['HUGO BOSS'],
      strictZeroAuth: true,
      dryRun: true,
      fetchOptions: {
        delayMs: 0,
        fetch: async () => new Response('Rate limit', { status: 429 }),
      },
    });
    assert.equal(strictReport.brands[0].status, 'blocked');
    assert.equal(strictReport.brands[0].rowCount, 0);

    // 3. --import-file direct import
    const importReport = await runSync({
      importFile: localJsonPath,
      brands: ['Massimo Dutti'],
      dryRun: true,
    });
    assert.equal(importReport.totalRows, 1);
    assert.equal(importReport.brands[0].channel, 'local_import');

    // 4. --channel local_repo
    const localRepoReport = await runSync({
      registry: mockRegPath,
      channel: 'local_repo',
      dryRun: true,
    });
    assert.equal(localRepoReport.brandsProcessed, 1);
    assert.equal(localRepoReport.brands[0].slug, 'hugo-boss');
    assert.equal(localRepoReport.totalRows, 1);

    // 5. --hub-preset with mocked feedUrl
    const presetReport = await runSync({
      hubPreset: 'zalando',
      feedUrl: 'https://feeds.example.com/zalando.csv',
      brandFilter: ['Massimo Dutti'],
      dryRun: true,
      fetchOptions: {
        fetch: async () =>
          new Response(
            'aw_product_id,product_name,brand_name,search_price,currency,merchant_image_url,aw_deep_link,merchant_category,gender\nZ1,Linen Shirt,Massimo Dutti,89.00,EUR,https://cdn.example.com/md.jpg,https://www.awin1.com/1,Shirts,Men\nZ2,Other Tee,Other,20.00,EUR,https://cdn.example.com/o.jpg,https://www.awin1.com/2,Tops,Men',
            { status: 200 }
          ),
      },
    });
    assert.equal(presetReport.brands[0].source, 'affiliate_zalando');
    assert.equal(presetReport.totalRows, 1);
    assert.equal(presetReport.brands[0].skips.brand_filtered, 1);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('data/catalog_hub/brands.registry.json satisfies 3-tier expansion schema (262 entries, 98 live_verified, 56 multi-brand hubs, 41 openZeroAuthHubs, 7 localCatalogFiles)', () => {
  const registryPath = path.resolve(process.cwd(), 'data/catalog_hub/brands.registry.json');
  assert.equal(fs.existsSync(registryPath), true, 'brands.registry.json must exist');

  const registry = JSON.parse(fs.readFileSync(registryPath, 'utf8'));
  assert.equal(registry.schemaVersion, 1);
  assert.ok(registry.updatedAt, 'updatedAt must be set');
  assert.ok(Array.isArray(registry.brands), 'brands must be an array');
  assert.equal(
    registry.brands.length,
    262,
    `expected 262 brands/hubs in expanded registry, got ${registry.brands.length}`
  );

  const slugs = new Set(registry.brands.map((b) => b?.slug).filter(Boolean));
  const seenSlugs = new Set();
  const validTiers = new Set([
    'ultra_luxury',
    'luxury_hub',
    'high_street',
    'contemporary',
    'streetwear',
    'athleisure',
    'footwear',
    'menswear_tailoring',
  ]);
  const validRegions = new Set([
    'global',
    'italy',
    'spain',
    'france',
    'uk',
    'us',
    'germany',
    'nordics',
    'japan',
    'cis',
  ]);
  const validChannels = new Set([
    'shopify_json',
    'affiliate_rakuten',
    'affiliate_awin',
    'affiliate_impact',
    'affiliate_cj',
    'affiliate_partnerize',
    'affiliate_admitad',
    'jsonld_sitemap',
  ]);
  const validStatuses = new Set([
    'live_verified',
    'affiliate_ready',
    'blocked_direct_use_affiliate',
  ]);

  let liveVerifiedTotal = 0;
  let liveVerifiedShopify = 0;
  let liveVerifiedJsonld = 0;
  let fixedCurrencyShopify = 0;
  let liveMultiBrandHubs = 0;
  let brandsWithOpenZeroAuthHubs = 0;
  let brandsWithLocalCatalogFiles = 0;

  for (const b of registry.brands) {
    assert.ok(b.slug && typeof b.slug === 'string', 'brand slug required');
    assert.equal(seenSlugs.has(b.slug), false, `duplicate brand slug: ${b.slug}`);
    seenSlugs.add(b.slug);

    assert.ok(b.name && typeof b.name === 'string', `brand name required for ${b.slug}`);
    assert.ok(validTiers.has(b.tier), `invalid tier "${b.tier}" for ${b.slug}`);
    assert.ok(validRegions.has(b.region), `invalid region "${b.region}" for ${b.slug}`);
    assert.ok(validChannels.has(b.channel), `invalid channel "${b.channel}" for ${b.slug}`);
    assert.ok(validStatuses.has(b.status), `invalid status "${b.status}" for ${b.slug}`);
    assert.match(String(b.baseUrl || ''), /^https:\/\//, `baseUrl must be https for ${b.slug}`);
    assert.ok(Array.isArray(b.carriedByHubs), `carriedByHubs must be an array for ${b.slug}`);
    for (const hubSlug of b.carriedByHubs) {
      assert.ok(slugs.has(hubSlug), `carriedByHubs reference "${hubSlug}" on ${b.slug} must exist in registry`);
    }

    if (b.currency !== null && b.currency !== undefined) {
      assert.match(String(b.currency), /^[A-Z]{3}$/, `invalid ISO currency "${b.currency}" for ${b.slug}`);
    }

    if (b.status === 'live_verified') {
      liveVerifiedTotal += 1;
      if (b.isMultiBrandHub === true) {
        liveMultiBrandHubs += 1;
        if (b.verifiedDesignerCollections && typeof b.verifiedDesignerCollections === 'object') {
          for (const [brandKey, handle] of Object.entries(b.verifiedDesignerCollections)) {
            assert.ok(brandKey && typeof handle === 'string' && handle.length > 0, `invalid verifiedDesignerCollections on ${b.slug}`);
          }
        }
      }
      if (b.channel === 'shopify_json') {
        liveVerifiedShopify += 1;
        if (b.currency !== null && b.currency !== undefined) {
          fixedCurrencyShopify += 1;
        } else {
          assert.match(
            String(b.notes || ''),
            /detectShopifyCurrency|geo-localiz/i,
            `live_verified shopify_json brand ${b.slug} with null currency must explain runtime detection`
          );
        }
      } else if (b.channel === 'jsonld_sitemap') {
        liveVerifiedJsonld += 1;
      }
    }

    if (Array.isArray(b.openZeroAuthHubs) && b.openZeroAuthHubs.length > 0) {
      brandsWithOpenZeroAuthHubs += 1;
      for (const hubRef of b.openZeroAuthHubs) {
        assert.ok(slugs.has(hubRef.hubSlug), `openZeroAuthHubs hubSlug "${hubRef.hubSlug}" on ${b.slug} must exist in registry`);
        assert.ok(hubRef.collectionHandle && typeof hubRef.collectionHandle === 'string', `collectionHandle required on ${b.slug}`);
      }
    }

    if (Array.isArray(b.localCatalogFiles) && b.localCatalogFiles.length > 0) {
      brandsWithLocalCatalogFiles += 1;
      for (const relPath of b.localCatalogFiles) {
        assert.equal(fs.existsSync(path.resolve(process.cwd(), relPath)), true, `missing localCatalogFile ${relPath} on ${b.slug}`);
      }
    }

    if (Array.isArray(b.affiliateNetworks) && b.affiliateNetworks.length > 0) {
      for (const net of b.affiliateNetworks) {
        assert.ok(net.network, `affiliateNetworks.network required for ${b.slug}`);
        assert.ok(net.feedFormat, `affiliateNetworks.feedFormat required for ${b.slug}`);
        assert.ok(net.signupUrl, `affiliateNetworks.signupUrl required for ${b.slug}`);
      }
    }
  }

  assert.equal(liveVerifiedTotal, 98, `expected 98 live_verified brands, got ${liveVerifiedTotal}`);
  assert.equal(liveVerifiedShopify, 95, `expected 95 live_verified shopify_json brands, got ${liveVerifiedShopify}`);
  assert.equal(liveVerifiedJsonld, 3, `expected 3 live_verified jsonld_sitemap brands, got ${liveVerifiedJsonld}`);
  assert.ok(fixedCurrencyShopify >= 55, `expected >=55 fixed-currency shopify_json brands, got ${fixedCurrencyShopify}`);
  assert.equal(liveMultiBrandHubs, 56, `expected 56 live_verified multi-brand hubs, got ${liveMultiBrandHubs}`);
  assert.equal(brandsWithOpenZeroAuthHubs, 41, `expected 41 brands with openZeroAuthHubs, got ${brandsWithOpenZeroAuthHubs}`);
  assert.equal(brandsWithLocalCatalogFiles, 7, `expected 7 brands with localCatalogFiles, got ${brandsWithLocalCatalogFiles}`);

  for (const requiredSlug of [
    'loro-piana',
    'massimo-dutti',
    'ralph-lauren',
    'zara',
    'cos',
    'mango',
    'uniqlo',
    'hm',
    'hugo-boss',
    'louis-vuitton',
    'chanel',
    'hermes',
  ]) {
    assert.ok(slugs.has(requiredSlug), `missing required target brand ${requiredSlug}`);
  }
});

test('findBrandCoverage resolves 3-tier coverage for Louis Vuitton, Chanel, Hermès, HUGO BOSS, Massimo Dutti, and Ralph Lauren', () => {
  const registryPath = path.resolve(process.cwd(), 'data/catalog_hub/brands.registry.json');
  const registry = JSON.parse(fs.readFileSync(registryPath, 'utf8'));

  const lv = findBrandCoverage(registry, 'Louis Vuitton');
  assert.equal(lv.matchCount, 1);
  assert.equal(lv.matches[0].tierA.ready, true);
  assert.ok(lv.matches[0].tierA.openZeroAuthHubs.length >= 7);
  assert.equal(lv.matches[0].tierB.ready, false);
  assert.equal(lv.matches[0].tierC.ready, true);

  const ch = findBrandCoverage(registry, 'Chanel');
  assert.equal(ch.matchCount, 1);
  assert.equal(ch.matches[0].tierA.ready, true);
  assert.ok(ch.matches[0].tierA.openZeroAuthHubs.length >= 8);

  const her = findBrandCoverage(registry, 'Hermès');
  assert.equal(her.matchCount, 1);
  assert.equal(her.matches[0].tierA.ready, true);
  assert.ok(her.matches[0].tierA.openZeroAuthHubs.length >= 8);

  const boss = findBrandCoverage(registry, 'HUGO BOSS');
  assert.equal(boss.matchCount, 1);
  assert.equal(boss.matches[0].tierA.ready, true);
  assert.equal(boss.matches[0].tierB.ready, true);
  assert.ok(boss.matches[0].tierB.localCatalogFiles.includes('data/shop_catalog_boss.json'));

  const md = findBrandCoverage(registry, 'Massimo Dutti');
  assert.equal(md.matchCount, 1);
  assert.equal(md.matches[0].slug, 'massimo-dutti');
  assert.equal(md.matches[0].tierA.ready, false);
  assert.equal(md.matches[0].tierB.ready, true);
  assert.ok(md.matches[0].localFallbackFiles.includes('data/shop_catalog_massimo_dutti.json'));
  assert.ok(md.matches[0].carriedByHubs.some((h) => h.slug === 'zalando'));
  assert.ok(md.matches[0].carriedByHubs.some((h) => h.slug === 'lamoda'));

  const rl = findBrandCoverage(registry, 'Ralph Lauren');
  assert.equal(rl.matchCount, 1);
  assert.equal(rl.matches[0].slug, 'ralph-lauren');
  assert.equal(rl.matches[0].zeroAuthReady, true);
});
