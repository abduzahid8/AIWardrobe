import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MASSIMO_SOURCE,
  ZARA_SOURCE,
  buildShoeIntelligenceRow,
  isValidUzImageUrl,
  isValidUzPdpUrl,
  normalizeUzShoeItem,
  planUniqueShoeAdditions,
  verifyImageUrl,
} from './import_uz_footwear.mjs';

test('normalizeUzShoeItem accepts valid Zara UZ and Massimo Dutti UZ shoes in UZS', () => {
  const zara = normalizeUzShoeItem({
    brand: 'Zara',
    name: 'Leather Penny Loafers',
    price: 1299900,
    currency: 'UZS',
    source_url: 'https://www.zara.com/uz/en/leather-penny-loafers-p12345.html',
    image_url: 'https://static.zara.net/assets/public/abc/12345.jpg',
  });
  assert.ok(zara);
  assert.equal(zara.source, ZARA_SOURCE);
  assert.equal(zara.currency, 'UZS');
  assert.equal(zara.garment_type, 'shoes');

  const massimo = normalizeUzShoeItem({
    brand: 'Massimo Dutti',
    name: 'Suede Chelsea Boots',
    price: 2490000,
    currency: 'UZS',
    source_url: 'https://www.massimodutti.com/uz/en/suede-chelsea-boots-l12345',
    image_url: 'https://static.massimodutti.net/assets/public/xyz/12345.jpg',
  });
  assert.ok(massimo);
  assert.equal(massimo.source, MASSIMO_SOURCE);
});

test('normalizeUzShoeItem rejects non-UZS, non-UZ PDP, disallowed image hosts, and non-footwear', () => {
  assert.equal(normalizeUzShoeItem({
    brand: 'Zara', name: 'Loafers', price: 100, currency: 'USD',
    source_url: 'https://www.zara.com/uz/en/loafers-p1.html',
    image_url: 'https://static.zara.net/a.jpg',
  }), null);

  assert.equal(normalizeUzShoeItem({
    brand: 'Zara', name: 'Loafers', price: 1000000, currency: 'UZS',
    source_url: 'https://www.zara.com/us/en/loafers-p1.html',
    image_url: 'https://static.zara.net/a.jpg',
  }), null);

  assert.equal(normalizeUzShoeItem({
    brand: 'Zara', name: '3-Pack Cotton Socks', price: 199000, currency: 'UZS',
    source_url: 'https://www.zara.com/uz/en/socks-p1.html',
    image_url: 'https://static.zara.net/a.jpg',
  }), null);

  assert.equal(isValidUzPdpUrl('https://www.zara.com/uz/en/x-p1.html', 'Zara'), true);
  assert.equal(isValidUzImageUrl('https://cdn.shopify.com/x.jpg'), false);
});

test('verifyImageUrl enforces HTTP 200, image/* Content-Type, and >5KB', async () => {
  const okFetch = async () => new Response(new Uint8Array(6000), { status: 200, headers: { 'content-type': 'image/jpeg' } });
  const badFetch = async () => new Response(new Uint8Array(1024), { status: 200, headers: { 'content-type': 'image/jpeg' } });
  assert.equal((await verifyImageUrl('https://static.zara.net/a.jpg', okFetch)).ok, true);
  assert.equal((await verifyImageUrl('https://static.zara.net/a.jpg', badFetch)).ok, false);
});

test('planUniqueShoeAdditions deduplicates image_url and (brand, name)', () => {
  const existing = [
    { garment_type: 'shoes', category: 'shoes', brand: 'Zara', name: 'Leather Loafers', image_url: 'https://static.zara.net/1.jpg' },
  ];
  const candidates = [
    { id: 'z1', brand: 'Zara', name: 'Leather Loafers', image_url: 'https://static.zara.net/2.jpg' },
    { id: 'z2', brand: 'Zara', name: 'Suede Loafers', image_url: 'https://static.zara.net/1.jpg' },
    { id: 'z3', brand: 'Zara', name: 'Leather Derby Shoes', image_url: 'https://static.zara.net/3.jpg' },
  ];
  const { selected, skipped } = planUniqueShoeAdditions({ candidates, existingActiveRows: existing });
  assert.deepEqual(selected.map((x) => x.id), ['z3']);
  assert.equal(skipped.length, 2);
});

test('buildShoeIntelligenceRow derives v1 shoes intelligence from UZ shoe metadata', () => {
  const intel = buildShoeIntelligenceRow({
    id: 'zara-uz-123',
    name: 'Leather Chelsea Boots',
    brand: 'Zara',
    description: 'Zara Uzbekistan men footwear product-only',
    category: 'shoes',
    garment_type: 'shoes',
    image_url: 'https://static.zara.net/3.jpg',
    source_url: 'https://www.zara.com/uz/en/chelsea-p1.html',
    is_active: true,
  });
  assert.equal(intel.version, 1);
  assert.equal(intel.slot, 'shoes');
  assert.equal(intel.subtype, 'chelsea');
  assert.match(intel.search_document, /'chelsea':/);
});
