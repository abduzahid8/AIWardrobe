import test from 'node:test';
import assert from 'node:assert/strict';
import {
  VALID_CATEGORIES,
  VALID_GARMENT_TYPES,
  VALID_GENDERS,
  isNonApparelItem,
  inferCategoryAndGarmentType,
  inferGender,
  parsePriceNumber,
  normalizeCatalogRow,
  normalizeBrandToken,
  parseBrandFilterList,
  matchesBrandFilter,
  deduplicateRows,
} from '../normalizer.mjs';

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

const BASE_VALID_ROW = {
  external_id: 'SKU-1001',
  brand: 'Buck Mason',
  name: 'Pima Curved Hem Tee',
  price: '48.00',
  currency: 'USD',
  product_type: 'T-Shirts',
  tags: ['menswear', 'cotton'],
  description: '<p>Soft supima cotton crewneck tee.</p>',
  image_url: 'https://cdn.example.com/images/tee.jpg&w=1024',
  source_url: 'https://www.buckmason.com/products/pima-curved-hem-tee',
};

test('Gate F currency honesty rejects missing, empty, or invalid ISO currencies without defaulting', () => {
  for (const badCurrency of [undefined, null, '', '   ', 'US', 'EURO', 'XXX', '123']) {
    const skips = {};
    const row = normalizeCatalogRow(
      { ...BASE_VALID_ROW, currency: badCurrency },
      { source: 'shopify_buckmason', declaredCurrency: null },
      skips
    );
    assert.equal(row, null, `expected null for currency=${String(badCurrency)}`);
    assert.equal(skips.currency_unknown, 1);
  }

  // Row currency takes precedence, or falls back to explicitly declaredCurrency (never hardcoded default)
  const skips = {};
  const rowFromCtx = normalizeCatalogRow(
    { ...BASE_VALID_ROW, currency: '' },
    { source: 'shopify_buckmason', declaredCurrency: 'GBP' },
    skips
  );
  assert.ok(rowFromCtx);
  assert.equal(rowFromCtx.currency, 'GBP');

  // RUR legacy Russian ruble code normalizes to RUB
  const rowRur = normalizeCatalogRow(
    { ...BASE_VALID_ROW, currency: 'rur' },
    { source: 'affiliate_admitad' },
    {}
  );
  assert.ok(rowRur);
  assert.equal(rowRur.currency, 'RUB');
});

test('Positive finite price validation rejects <= 0, NaN, Infinity, and unparseable values', () => {
  assert.equal(parsePriceNumber('$1,299.50'), 1299.5);
  assert.equal(parsePriceNumber('1.299,50 EUR'), 1299.5);
  assert.equal(parsePriceNumber('299,99'), 299.99);
  assert.equal(parsePriceNumber('1.299.000'), 1299000);
  assert.equal(parsePriceNumber('-49.99'), -49.99);
  assert.equal(parsePriceNumber(Number.NaN), null);
  assert.equal(parsePriceNumber(Number.POSITIVE_INFINITY), null);
  assert.equal(parsePriceNumber('free'), null);

  for (const badPrice of [0, '0.00', -15, '-20.00', Number.NaN, Number.POSITIVE_INFINITY, 'N/A', null, '']) {
    const skips = {};
    const row = normalizeCatalogRow(
      { ...BASE_VALID_ROW, price: badPrice },
      { source: 'shopify_test' },
      skips
    );
    assert.equal(row, null, `expected null for price=${String(badPrice)}`);
    assert.equal(skips.invalid_price, 1);
  }
});

test('Non-apparel filtering excludes accessories/merchandise and keeps real garments', () => {
  const nonApparelNames = [
    'Digital Gift Card - $100',
    'E-Gift Card',
    'Scented Soy Candle',
    'Signature Fragrance Set',
    'Cedarwood Perfume 50ml',
    'Eau de Parfum Intense',
    'Cedar Shoe Tree',
    'Leather Shoe Polish',
    'Sneaker Cleaner Kit',
    'Waterproofing Spray',
    'Leather Keychain',
    'Brand Sticker Pack',
    'Coffee Table Book',
    'Cotton Beach Towel',
    'Wool Throw Blanket',
    'Ceramic Coffee Mug',
    'Insulated Water Bottle',
    'iPhone Case Leather',
    'Luxury Gift Box',
  ];

  for (const title of nonApparelNames) {
    assert.equal(isNonApparelItem(title), true, `expected non-apparel: ${title}`);
    const skips = {};
    const row = normalizeCatalogRow(
      { ...BASE_VALID_ROW, name: title },
      { source: 'shopify_test' },
      skips
    );
    assert.equal(row, null, `expected normalizeCatalogRow null for ${title}`);
    assert.equal(skips.non_apparel, 1);
  }

  for (const apparel of [
    'Cashmere Crewneck Sweater',
    'Leather Chelsea Boots',
    'Classic Oxford Shirt',
    'Selvedge Denim Jacket',
    'Silk Slip Dress',
  ]) {
    assert.equal(isNonApparelItem(apparel), false, `expected apparel: ${apparel}`);
  }
});

test('Category, garment_type, and gender inference obey canonical enums and edge cases', () => {
  assert.deepEqual(inferCategoryAndGarmentType('Leather Chelsea Boots'), {
    category: 'shoes',
    garment_type: 'shoes',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Goodyear Welted Oxford Shoes'), {
    category: 'shoes',
    garment_type: 'shoes',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Classic Oxford Shirt'), {
    category: 'tops',
    garment_type: 'upper_body',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Bootcut Selvedge Jeans'), {
    category: 'bottoms',
    garment_type: 'lower_body',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Indigo Denim Jacket'), {
    category: 'outerwear',
    garment_type: 'upper_body',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Italian Wool Suit Jacket'), {
    category: 'outerwear',
    garment_type: 'upper_body',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Two-Piece Linen Suit'), {
    category: 'outfits',
    garment_type: 'outfit',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Midi Silk Wrap Dress'), {
    category: 'dresses',
    garment_type: 'dresses',
  });
  assert.deepEqual(inferCategoryAndGarmentType('Pleated Chino Trousers'), {
    category: 'bottoms',
    garment_type: 'lower_body',
  });

  // Gender inference
  assert.equal(inferGender({ name: 'Menswear Merino Polo' }), 'menswear');
  assert.equal(inferGender({ name: 'Womens Cashmere Cardigan' }), 'womenswear');
  assert.equal(inferGender({ name: 'Unisex Heavyweight Hoodie' }), 'unisex');
  assert.equal(inferGender({ name: 'Куртка мужская кожаная' }), 'menswear');
  assert.equal(inferGender({ name: 'Платье женское шелковое' }), 'womenswear');
  assert.equal(inferGender({ name: 'Silk Gown', category: 'dresses' }), 'womenswear');
  assert.equal(inferGender({ name: 'Minimalist Belt Bag' }, 'womenswear'), 'womenswear');
  assert.equal(inferGender({ name: 'Canvas Overshirt' }), 'unisex');

  for (const c of VALID_CATEGORIES) assert.equal(typeof c, 'string');
  for (const g of VALID_GARMENT_TYPES) assert.equal(typeof g, 'string');
  for (const gen of VALID_GENDERS) assert.equal(typeof gen, 'string');
});

test('HTTPS URL validation and normalizeCatalogImageUrl repair work properly', () => {
  const row = normalizeCatalogRow(
    {
      ...BASE_VALID_ROW,
      image_url: '//cdn.example.com/look.jpg&w=1024',
    },
    { source: 'shopify_test' },
    {}
  );
  assert.ok(row);
  assert.equal(row.image_url, 'https://cdn.example.com/look.jpg?w=1024');

  // HTTP (non-HTTPS) image_url and source_url must be rejected
  const skipsImg = {};
  assert.equal(
    normalizeCatalogRow(
      { ...BASE_VALID_ROW, image_url: 'http://cdn.example.com/tee.jpg' },
      { source: 'shopify_test' },
      skipsImg
    ),
    null
  );
  assert.equal(skipsImg.invalid_image, 1);

  const skipsUrl = {};
  assert.equal(
    normalizeCatalogRow(
      { ...BASE_VALID_ROW, source_url: 'http://example.com/products/tee' },
      { source: 'shopify_test' },
      skipsUrl
    ),
    null
  );
  assert.equal(skipsUrl.invalid_source_url, 1);
});

test('Deterministic IDs, deduplication, and exact 17 shop_catalog columns', () => {
  const fixedNow = '2026-12-05T12:00:00.000Z';
  const rowA = normalizeCatalogRow(BASE_VALID_ROW, { source: 'shopify_buckmason', now: fixedNow }, {});
  const rowB = normalizeCatalogRow(BASE_VALID_ROW, { source: 'shopify_buckmason', now: fixedNow }, {});

  assert.ok(rowA);
  assert.deepEqual(Object.keys(rowA).sort(), EXPECTED_SHOP_CATALOG_COLUMNS);
  assert.equal(Object.keys(rowA).length, 17);
  assert.equal(rowA.id, rowB.id);
  assert.equal(rowA.description, 'Soft supima cotton crewneck tee.');
  assert.equal(rowA.is_active, true);
  assert.equal(rowA.last_seen_at, fixedNow);
  assert.equal(rowA.updated_at, fixedNow);

  // Without external_id, deterministic hash-based ID is still stable
  const noExt1 = normalizeCatalogRow({ ...BASE_VALID_ROW, external_id: null }, { source: 'shopify_buckmason', now: fixedNow }, {});
  const noExt2 = normalizeCatalogRow({ ...BASE_VALID_ROW, external_id: null }, { source: 'shopify_buckmason', now: fixedNow }, {});
  assert.ok(noExt1?.id);
  assert.equal(noExt1.id, noExt2.id);

  // Deduplication removes duplicate id and duplicate (source, external_id) while keeping distinct sources
  const dupByExternal = { ...rowA, id: 'different-id-same-ext' };
  const otherSourceSameExt = { ...rowA, id: 'other-source-SKU-1001', source: 'shopify_other' };
  const deduped = deduplicateRows([rowA, rowB, dupByExternal, otherSourceSameExt]);
  assert.equal(deduped.length, 2);
  assert.equal(deduped[0].id, rowA.id);
  assert.equal(deduped[1].id, otherSourceSameExt.id);
});

test('normalizeBrandToken folds diacritics (NFKD) and parseBrandFilterList expands BRAND_FILTER_SYNONYMS', () => {
  assert.equal(normalizeBrandToken('Hermès'), 'hermes');
  assert.equal(normalizeBrandToken('Aimé Leon Dore'), 'aime leon dore');
  assert.equal(normalizeBrandToken('H&M'), 'h m');

  const hermesTokens = parseBrandFilterList('Hermès');
  assert.equal(matchesBrandFilter('HERMES', hermesTokens), true);
  assert.equal(matchesBrandFilter('Hermès Paris', hermesTokens), true);

  const bossTokens = parseBrandFilterList('HUGO BOSS');
  assert.equal(matchesBrandFilter('Boss Business', bossTokens), true);
  assert.equal(matchesBrandFilter('Boss Bodywear', bossTokens), true);
  assert.equal(matchesBrandFilter('BOSS', bossTokens), true);
  assert.equal(matchesBrandFilter('Other Brand', bossTokens), false);
});
