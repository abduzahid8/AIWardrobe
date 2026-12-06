import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  parseLocalCatalogFile,
  loadLocalRepoBrandCatalog,
} from '../connectors/local.mjs';

const EXPECTED_SHOP_CATALOG_COLUMNS = [
  'brand',
  'category',
  'currency',
  'description',
  'external_id',
  'garment_type',
  'gender',
  'id',
  'image_url',
  'is_active',
  'last_seen_at',
  'name',
  'price',
  'source',
  'source_url',
  'sort_order',
  'updated_at',
].sort();

test('parseLocalCatalogFile supports JSON array, { products }, { items }, and browser-capture aliases with exact 17 columns', () => {
  const flatArray = JSON.stringify([
    {
      sku: 'ZR-001',
      title: 'Double-Breasted Wool Coat',
      vendor: 'Zara',
      sale_price: '199.00',
      priceCurrency: 'USD',
      img: 'https://static.zara.net/photos/coat.jpg&w=1024',
      product_url: 'https://www.zara.com/us/en/wool-coat-p1.html',
      product_type: 'Outerwear',
      gender: 'women',
    },
    {
      sku: 'ZR-002',
      title: 'Scented Home Candle',
      vendor: 'Zara',
      price: '29.00',
      currency: 'USD',
      image_url: 'https://static.zara.net/photos/candle.jpg',
      url: 'https://www.zara.com/us/en/candle.html',
    },
    {
      sku: 'ZR-003',
      title: 'Missing Currency Trousers',
      vendor: 'Zara',
      price: '89.00',
      image_url: 'https://static.zara.net/photos/trousers.jpg',
      url: 'https://www.zara.com/us/en/trousers.html',
    },
  ]);

  const resArr = parseLocalCatalogFile({
    filePath: 'zara_export.json',
    content: flatArray,
    now: '2026-12-05T15:00:00.000Z',
  });
  assert.equal(resArr.format, 'json');
  assert.equal(resArr.rows.length, 1);
  assert.equal(resArr.skips.non_apparel, 1);
  assert.equal(resArr.skips.currency_unknown, 1);
  assert.deepEqual(Object.keys(resArr.rows[0]).sort(), EXPECTED_SHOP_CATALOG_COLUMNS);
  assert.equal(resArr.rows[0].image_url, 'https://static.zara.net/photos/coat.jpg?w=1024');
  assert.equal(resArr.rows[0].category, 'outerwear');
  assert.equal(resArr.rows[0].gender, 'womenswear');

  // { products: [...] } Shopify-style wrapper
  const productsDoc = JSON.stringify({
    products: [
      {
        id: 77,
        title: 'Cashmere Turtleneck',
        vendor: 'Chanel',
        images: [{ src: 'https://cdn.example.com/chanel-knit.jpg' }],
        variants: [{ price: '2450.00' }],
        currency: 'USD',
        url: 'https://www.chanel.com/us/fashion/knit',
        product_type: 'Sweaters',
      },
    ],
  });
  const resProducts = parseLocalCatalogFile({
    filePath: 'chanel_capture.json',
    content: productsDoc,
  });
  assert.equal(resProducts.rows.length, 1);
  assert.equal(resProducts.rows[0].brand, 'Chanel');
  assert.equal(resProducts.rows[0].price, 2450);

  // { items: [...] } wrapper with nested price object
  const itemsDoc = JSON.stringify({
    items: [
      {
        externalId: 'HER-99',
        product_name: 'Oran Calfskin Sandals',
        brand_name: 'Hermès',
        price: { amount: '760.00', currency: 'USD' },
        imageUrl: 'https://cdn.example.com/oran.jpg',
        official_url: 'https://www.hermes.com/us/en/oran',
        productType: 'Sandals',
      },
    ],
  });
  const resItems = parseLocalCatalogFile({
    filePath: 'hermes_items.json',
    content: itemsDoc,
  });
  assert.equal(resItems.rows.length, 1);
  assert.equal(resItems.rows[0].brand, 'Hermès');
  assert.equal(resItems.rows[0].category, 'shoes');
});

test('parseLocalCatalogFile supports CSV/TSV imports and deterministic IDs', () => {
  const tsv = [
    'sku\ttitle\tbrand\tprice\tcurrency\timage_url\tproduct_url\tcategory\tgender',
    'MD-1\tLinen Blend Blazer\tMassimo Dutti\t199.00\tEUR\thttps://static.massimodutti.net/blazer.jpg\thttps://www.massimodutti.com/blazer\tBlazers\tMen',
    'MD-2\tLeather Chelsea Boots\tMassimo Dutti\t229.00\tEUR\thttps://static.massimodutti.net/boots.jpg\thttps://www.massimodutti.com/boots\tShoes\tMen',
  ].join('\n');

  const r1 = parseLocalCatalogFile({ filePath: 'md_capture.tsv', content: tsv, source: 'local_md_test' });
  const r2 = parseLocalCatalogFile({ filePath: 'md_capture.tsv', content: tsv, source: 'local_md_test' });

  assert.equal(r1.format, 'tsv');
  assert.equal(r1.rows.length, 2);
  assert.equal(r1.rows[0].id, r2.rows[0].id);
  assert.equal(r1.rows[0].category, 'outerwear');
  assert.equal(r1.rows[1].category, 'shoes');
});

test('parseLocalCatalogFile skips inactive rows in mixed files unless includeInactive=true, while loadLocalRepoBrandCatalog activates all-inactive staged feeds like shop_catalog_boss.json', () => {
  const mixedJson = JSON.stringify([
    {
      external_id: 'A1',
      name: 'Active Merino Sweater',
      brand: 'COS',
      price: 115,
      currency: 'USD',
      image_url: 'https://cdn.example.com/a1.jpg',
      source_url: 'https://www.cos.com/a1',
      is_active: true,
    },
    {
      external_id: 'A2',
      name: 'Archived Merino Sweater',
      brand: 'COS',
      price: 115,
      currency: 'USD',
      image_url: 'https://cdn.example.com/a2.jpg',
      source_url: 'https://www.cos.com/a2',
      is_active: false,
    },
  ]);

  const skippedInactive = parseLocalCatalogFile({ filePath: 'mixed.json', content: mixedJson });
  assert.equal(skippedInactive.rows.length, 1);
  assert.equal(skippedInactive.skips.inactive, 1);

  const includedInactive = parseLocalCatalogFile({
    filePath: 'mixed.json',
    content: mixedJson,
    includeInactive: true,
  });
  assert.equal(includedInactive.rows.length, 2);
  assert.equal(includedInactive.includedInactiveCount, 1);
  assert.equal(includedInactive.rows[1].is_active, true);

  // Real repo staged feed: data/shop_catalog_boss.json (all rows is_active: false)
  const bossRes = loadLocalRepoBrandCatalog(
    {
      slug: 'hugo-boss',
      name: 'HUGO BOSS',
      localCatalogFiles: ['data/shop_catalog_boss.json'],
    },
    { maxItems: 10 }
  );
  assert.equal(bossRes.status, 'ok');
  assert.equal(bossRes.rows.length, 10);
  assert.equal(bossRes.includedInactiveCount, 10);
  assert.ok(bossRes.rows.every((r) => r.is_active === true));
  assert.deepEqual(Object.keys(bossRes.rows[0]).sort(), EXPECTED_SHOP_CATALOG_COLUMNS);

  // Real repo active feed: data/shop_catalog_massimo_dutti.json
  const mdRes = loadLocalRepoBrandCatalog(
    {
      slug: 'massimo-dutti',
      name: 'Massimo Dutti',
      localCatalogFiles: ['data/shop_catalog_massimo_dutti.json'],
    },
    { maxItems: 5 }
  );
  assert.equal(mdRes.status, 'ok');
  assert.equal(mdRes.rows.length, 5);
  assert.equal(mdRes.includedInactiveCount, 0);

  // Missing file handling
  const tmpMissing = loadLocalRepoBrandCatalog({
    slug: 'missing',
    name: 'Missing',
    localCatalogFiles: [path.join(os.tmpdir(), 'does-not-exist-catalog-12345.json')],
  });
  assert.equal(tmpMissing.status, 'no_local_files');
  assert.equal(tmpMissing.rows.length, 0);
});
