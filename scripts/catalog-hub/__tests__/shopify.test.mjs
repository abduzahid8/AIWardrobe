import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_DELAY_MS,
  fetchShopifyBrand,
  detectShopifyCurrency,
  normalizeShopifyProduct,
} from '../connectors/shopify.mjs';

function makeProduct(id, title, overrides = {}) {
  return {
    id,
    handle: `product-${id}`,
    title,
    vendor: 'TestBrand',
    product_type: 'Tops',
    tags: ['menswear'],
    body_html: '<p>Quality garment</p>',
    images: [{ src: `https://cdn.shopify.com/s/files/1/${id}.jpg&w=800` }],
    variants: [{ id: id * 10, price: '95.00', available: true }],
    ...overrides,
  };
}

test('detectShopifyCurrency extracts ISO currency from storefront HTML and returns null when absent', async () => {
  const htmlCases = [
    ['<html><script>Shopify.currency = {"active":"GBP","rate":"1.0"};</script></html>', 'GBP'],
    ["<html><script>Shopify.currency.active = 'eur';</script></html>", 'EUR'],
    ['<html><meta property="og:price:currency" content="CAD" /></html>', 'CAD'],
    ['<html><script type="application/ld+json">{"priceCurrency":"USD"}</script></html>', 'USD'],
    ['<html><body>No currency signal here</body></html>', null],
  ];

  for (const [html, expected] of htmlCases) {
    const detected = await detectShopifyCurrency('https://shop.example.com', {
      fetch: async () => new Response(html, { status: 200 }),
    });
    assert.equal(detected, expected);
  }
});

test('normalizeShopifyProduct enriches tags from collectionMap and repairs image URL', () => {
  const collectionMap = new Map([['101', ['Menswear', 'Outerwear']]]);
  const product = makeProduct(101, 'Waxed Field Coat', {
    product_type: '',
    tags: [],
  });
  const row = normalizeShopifyProduct(
    product,
    { slug: 'wax', name: 'Wax London', baseUrl: 'https://waxlondon.com', currency: 'GBP' },
    collectionMap,
    { now: '2026-12-05T12:00:00.000Z' },
    {}
  );

  assert.ok(row);
  assert.equal(row.currency, 'GBP');
  assert.equal(row.category, 'outerwear');
  assert.equal(row.gender, 'menswear');
  assert.equal(row.image_url, 'https://cdn.shopify.com/s/files/1/101.jpg?w=800');
  assert.equal(row.source_url, 'https://waxlondon.com/products/product-101');
  assert.equal(row.source, 'shopify_wax');
});

test('fetchShopifyBrand paginates /products.json, detects currency, and skips non-apparel', async () => {
  const requestedUrls = [];
  const res = await fetchShopifyBrand(
    { slug: 'sample', name: 'Sample Brand', baseUrl: 'https://sample.example.com' },
    {
      delayMs: 0,
      maxItems: 3,
      fetch: async (url) => {
        requestedUrls.push(url);
        if (url === 'https://sample.example.com') {
          return new Response('<script>Shopify.currency = {"active":"USD"};</script>', { status: 200 });
        }
        if (url.includes('/collections.json')) {
          return new Response(
            JSON.stringify({
              collections: [
                { handle: 'new-arrivals', title: 'New Arrivals' },
                { handle: 'menswear', title: 'Menswear' },
              ],
            }),
            { status: 200 }
          );
        }
        if (url.includes('page=1')) {
          return new Response(
            JSON.stringify({
              products: [
                makeProduct(1, 'Heavyweight Hoodie'),
                makeProduct(2, 'Gift Card $50'), // non-apparel skipped -> only 2 valid on page 1 < maxItems=3
                makeProduct(3, 'Selvedge Denim Jeans', { product_type: 'Jeans' }),
              ],
            }),
            { status: 200 }
          );
        }
        if (url.includes('page=2')) {
          return new Response(
            JSON.stringify({
              products: [
                makeProduct(4, 'Leather Chelsea Boots', { product_type: 'Boots' }),
                makeProduct(5, 'Extra Item Beyond Cap'),
              ],
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({ products: [] }), { status: 200 });
      },
    }
  );

  assert.equal(res.status, 'ok');
  assert.equal(res.currency, 'USD');
  assert.equal(res.collectionsCount, 2);
  assert.equal(res.rows.length, 3);
  assert.equal(res.skips.non_apparel, 1);
  assert.deepEqual(
    res.rows.map((r) => r.external_id),
    ['1', '3', '4']
  );
  assert.ok(requestedUrls.some((u) => u.includes('page=1')));
  assert.ok(requestedUrls.some((u) => u.includes('page=2')));
});

test('fetchShopifyBrand stops immediately on HTTP 403 and 429 with status=blocked and 0 rows', async () => {
  for (const status of [403, 429]) {
    let fetchCount = 0;
    const blocked = await fetchShopifyBrand(
      { slug: 'gated', name: 'Gated Brand', baseUrl: 'https://gated.example.com', currency: 'USD' },
      {
        delayMs: 0,
        fetch: async (url) => {
          fetchCount += 1;
          if (url.includes('/collections.json')) {
            return new Response(JSON.stringify({ collections: [] }), { status: 200 });
          }
          return new Response('Access Denied', { status });
        },
      }
    );

    assert.equal(blocked.status, 'blocked');
    assert.equal(blocked.httpStatus, status);
    assert.deepEqual(blocked.rows, []);
    assert.equal(fetchCount, 2, 'must stop immediately on first 403/429 without retry or bypass');
  }

  // Also stops immediately if currency homepage probe itself returns 403
  let probeFetchCount = 0;
  const blockedAtHome = await fetchShopifyBrand(
    { slug: 'cf', name: 'CF Brand', baseUrl: 'https://cf.example.com' },
    {
      delayMs: 0,
      fetch: async () => {
        probeFetchCount += 1;
        return new Response('Cloudflare', { status: 403 });
      },
    }
  );
  assert.equal(blockedAtHome.status, 'blocked');
  assert.equal(blockedAtHome.httpStatus, 403);
  assert.deepEqual(blockedAtHome.rows, []);
  assert.equal(probeFetchCount, 1);
});

test('fetchShopifyBrand supports multi-collection /collections/<handle>/products.json, vendor preservation, brandFilter, and single polite 429 Retry-After<=5 backoff', async () => {
  assert.equal(DEFAULT_DELAY_MS, 1200);

  const requestedUrls = [];
  const res = await fetchShopifyBrand(
    { slug: 'base-blu', name: 'Base Blu', baseUrl: 'https://www.baseblu.com', currency: 'EUR' },
    {
      delayMs: 0,
      collectionHandles: ['loro-piana-man', 'brunello-cucinelli-man'],
      brandFilter: 'Loro Piana',
      maxItems: 10,
      fetch: async (url) => {
        requestedUrls.push(url);
        if (url.includes('/collections/loro-piana-man/products.json')) {
          return new Response(
            JSON.stringify({
              products: [
                makeProduct(501, 'Cashmere Storm System Jacket', {
                  vendor: 'Loro Piana',
                  product_type: 'Outerwear',
                }),
                makeProduct(502, 'Suede Loafer', {
                  vendor: 'Brunello Cucinelli',
                  product_type: 'Shoes',
                }),
              ],
            }),
            { status: 200 }
          );
        }
        if (url.includes('/collections/brunello-cucinelli-man/products.json')) {
          return new Response(
            JSON.stringify({
              products: [
                makeProduct(503, 'Cashmere Crewneck', {
                  vendor: 'Brunello Cucinelli',
                  product_type: 'Sweaters',
                }),
              ],
            }),
            { status: 200 }
          );
        }
        return new Response('Unexpected URL', { status: 404 });
      },
    }
  );

  assert.equal(res.status, 'ok');
  assert.equal(res.rows.length, 1);
  assert.equal(res.rows[0].brand, 'Loro Piana');
  assert.equal(res.rows[0].currency, 'EUR');
  assert.equal(res.rows[0].category, 'outerwear');
  assert.equal(res.skips.brand_filtered, 2);
  assert.ok(requestedUrls.some((u) => u.includes('/collections/loro-piana-man/products.json')));
  assert.ok(requestedUrls.some((u) => u.includes('/collections/brunello-cucinelli-man/products.json')));
  assert.equal(requestedUrls.some((u) => u.includes('/collections.json')), false);

  // Polite single 429 Retry-After <= 5s backoff succeeds when retry returns 200
  let retryCalls = 0;
  const retriedOk = await fetchShopifyBrand(
    { slug: 'hub', name: 'Hub', baseUrl: 'https://hub.example.com', currency: 'USD' },
    {
      delayMs: 0,
      collectionHandle: 'gucci',
      fetch: async () => {
        retryCalls += 1;
        if (retryCalls === 1) {
          return new Response('Slow down', { status: 429, headers: { 'Retry-After': '0' } });
        }
        return new Response(
          JSON.stringify({
            products: [makeProduct(601, 'Wool Blazer', { vendor: 'Gucci', product_type: 'Blazers' })],
          }),
          { status: 200 }
        );
      },
    }
  );
  assert.equal(retryCalls, 2);
  assert.equal(retriedOk.status, 'ok');
  assert.equal(retriedOk.rows.length, 1);
  assert.equal(retriedOk.rows[0].brand, 'Gucci');

  // Repeat 429 (or Retry-After > 5s) stops immediately with status="blocked"
  let repeatCalls = 0;
  const repeatBlocked = await fetchShopifyBrand(
    { slug: 'hub2', name: 'Hub2', baseUrl: 'https://hub2.example.com', currency: 'USD' },
    {
      delayMs: 0,
      collectionHandle: 'prada',
      fetch: async () => {
        repeatCalls += 1;
        return new Response('Still limited', { status: 429, headers: { 'Retry-After': '0' } });
      },
    }
  );
  assert.equal(repeatCalls, 2);
  assert.equal(repeatBlocked.status, 'blocked');
  assert.equal(repeatBlocked.httpStatus, 429);
  assert.deepEqual(repeatBlocked.rows, []);

  let longRetryCalls = 0;
  const longRetryBlocked = await fetchShopifyBrand(
    { slug: 'hub3', name: 'Hub3', baseUrl: 'https://hub3.example.com', currency: 'USD' },
    {
      delayMs: 0,
      collectionHandle: 'prada',
      fetch: async () => {
        longRetryCalls += 1;
        return new Response('Long wait', { status: 429, headers: { 'Retry-After': '30' } });
      },
    }
  );
  assert.equal(longRetryCalls, 1);
  assert.equal(longRetryBlocked.status, 'blocked');
  assert.equal(longRetryBlocked.httpStatus, 429);
});
