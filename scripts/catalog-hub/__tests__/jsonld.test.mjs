import test from 'node:test';
import assert from 'node:assert/strict';
import {
  isUrlAllowedByRobots,
  extractJsonLdProducts,
  fetchJsonLdBrand,
} from '../connectors/jsonld.mjs';

test('isUrlAllowedByRobots obeys Disallow, Allow precedence, wildcard, and User-agent specificity', () => {
  const robots = `
User-agent: *
Disallow: /private/
Disallow: /checkout
Allow: /private/public-lookbook$

User-agent: AIWardrobeCatalogBot
Disallow: /admin/
Allow: /private/catalog/
`;

  // Specific User-agent group overrides wildcard group for AIWardrobeCatalogBot
  assert.equal(isUrlAllowedByRobots(robots, '/admin/settings'), false);
  assert.equal(isUrlAllowedByRobots(robots, '/private/catalog/shirt'), true);
  assert.equal(isUrlAllowedByRobots(robots, 'https://example.com/products/wool-coat'), true);

  // Wildcard agent obeys longest match and $ anchor
  assert.equal(isUrlAllowedByRobots(robots, '/private/secret', 'OtherBot/1.0'), false);
  assert.equal(isUrlAllowedByRobots(robots, '/private/public-lookbook', 'OtherBot/1.0'), true);
  assert.equal(isUrlAllowedByRobots(robots, '/private/public-lookbook/extra', 'OtherBot/1.0'), false);
  assert.equal(isUrlAllowedByRobots(robots, '/checkout/step1', 'OtherBot/1.0'), false);

  // Empty robots.txt or empty Disallow allows all
  assert.equal(isUrlAllowedByRobots('User-agent: *\nDisallow:\n', '/anything'), true);
  assert.equal(isUrlAllowedByRobots('', '/anything'), true);
});

test('extractJsonLdProducts handles @graph, Product, Offer, AggregateOffer, and ProductGroup', () => {
  const html = `
  <html>
    <head>
      <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@graph": [
            { "@type": "Organization", "name": "Studio" },
            {
              "@type": "Product",
              "sku": "GR-100",
              "name": "Double Wool Overcoat",
              "brand": { "@type": "Brand", "name": "COS" },
              "category": "Outerwear",
              "image": ["https://cdn.example.com/cos-coat.jpg"],
              "offers": [
                {
                  "@type": "Offer",
                  "price": "350.00",
                  "priceCurrency": "USD",
                  "availability": "https://schema.org/OutOfStock"
                },
                {
                  "@type": "Offer",
                  "price": "295.00",
                  "priceCurrency": "USD",
                  "availability": "https://schema.org/InStock"
                }
              ]
            }
          ]
        }
      </script>
      <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "Product",
          "productID": "AGG-200",
          "name": "Pleated Linen Trousers",
          "brand": "Arket",
          "image": { "@type": "ImageObject", "url": "/media/trousers.jpg" },
          "offers": {
            "@type": "AggregateOffer",
            "lowPrice": "115.00",
            "highPrice": "140.00",
            "priceCurrency": "EUR"
          }
        }
      </script>
      <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "ProductGroup",
          "name": "Merino Knit Polo",
          "brand": { "@type": "Brand", "name": "Sunspel" },
          "audience": { "suggestedGender": "menswear" },
          "hasVariant": [
            {
              "@type": "Product",
              "sku": "VAR-1",
              "image": "https://cdn.example.com/polo-navy.jpg",
              "offers": { "@type": "Offer", "price": "190", "priceCurrency": "GBP" }
            }
          ]
        }
      </script>
      <script type="application/ld+json">{ invalid json here</script>
    </head>
  </html>`;

  const items = extractJsonLdProducts(html, 'https://shop.example.com/p/coat');
  assert.equal(items.length, 3);

  // @graph Product prefers InStock Offer
  assert.equal(items[0].external_id, 'GR-100');
  assert.equal(items[0].brand, 'COS');
  assert.equal(items[0].price, 295);
  assert.equal(items[0].currency, 'USD');

  // AggregateOffer uses lowPrice and resolves relative image URL
  assert.equal(items[1].external_id, 'AGG-200');
  assert.equal(items[1].price, 115);
  assert.equal(items[1].currency, 'EUR');
  assert.equal(items[1].image_url, 'https://shop.example.com/media/trousers.jpg');

  // ProductGroup variant inherits parent name, brand, audience.suggestedGender
  assert.equal(items[2].external_id, 'VAR-1');
  assert.equal(items[2].name, 'Merino Knit Polo');
  assert.equal(items[2].brand, 'Sunspel');
  assert.equal(items[2].gender, 'menswear');
  assert.equal(items[2].currency, 'GBP');
});

test('fetchJsonLdBrand obeys robots.txt, parses sitemap + pages, and stops cleanly on 403/429', async () => {
  const fetched = [];
  const res = await fetchJsonLdBrand(
    { slug: 'editorial', name: 'Editorial Brand', baseUrl: 'https://editorial.example.com' },
    {
      delayMs: 0,
      maxItems: 5,
      fetch: async (url) => {
        fetched.push(url);
        if (url === 'https://editorial.example.com/robots.txt') {
          return new Response(
            'User-agent: *\nDisallow: /products/disallowed-secret\nSitemap: https://editorial.example.com/sitemap.xml\n',
            { status: 200 }
          );
        }
        if (url === 'https://editorial.example.com/sitemap.xml') {
          return new Response(
            `<?xml version="1.0" encoding="UTF-8"?>
             <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
               <url><loc>https://editorial.example.com/products/disallowed-secret</loc></url>
               <url><loc>https://editorial.example.com/products/cashmere-cardigan</loc></url>
             </urlset>`,
            { status: 200 }
          );
        }
        if (url === 'https://editorial.example.com/products/cashmere-cardigan') {
          return new Response(
            `<script type="application/ld+json">
              {
                "@type": "Product",
                "sku": "ED-1",
                "name": "Cashmere Cardigan",
                "brand": "Editorial Brand",
                "image": "https://cdn.example.com/cardigan.jpg",
                "offers": { "@type": "Offer", "price": "260.00", "priceCurrency": "EUR" }
              }
            </script>`,
            { status: 200 }
          );
        }
        return new Response('Not found', { status: 404 });
      },
    }
  );

  assert.equal(res.status, 'ok');
  assert.equal(res.rows.length, 1);
  assert.equal(res.skips.robots_disallowed, 1);
  assert.equal(res.rows[0].currency, 'EUR');
  assert.equal(res.rows[0].category, 'tops');
  assert.equal(
    fetched.includes('https://editorial.example.com/products/disallowed-secret'),
    false,
    'disallowed URL must never be fetched'
  );

  // Graceful 403/429 abort
  for (const status of [403, 429]) {
    let calls = 0;
    const blocked = await fetchJsonLdBrand(
      { slug: 'blocked', name: 'Blocked', baseUrl: 'https://blocked.example.com' },
      {
        delayMs: 0,
        fetch: async () => {
          calls += 1;
          return new Response('Blocked', { status });
        },
      }
    );
    assert.equal(blocked.status, 'blocked');
    assert.equal(blocked.httpStatus, status);
    assert.deepEqual(blocked.rows, []);
    assert.equal(calls, 1);
  }
});
