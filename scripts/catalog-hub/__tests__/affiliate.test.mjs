import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import {
  AFFILIATE_HUB_PRESETS,
  getAffiliateHubPreset,
  listAffiliateHubPresets,
  parseAffiliateFeed,
  fetchImpactCatalog,
  fetchCjCatalog,
  fetchAffiliateFeedUrl,
} from '../connectors/affiliate.mjs';

test('Awin CSV plain and gzipped Buffer decompress cleanly with multi-brand rows', () => {
  const csv = [
    'aw_product_id,product_name,brand_name,search_price,currency,merchant_image_url,aw_deep_link,merchant_category,fashion_suitable_for',
    'AW101,Oversized Wool Overcoat,Acne Studios,850.00,EUR,https://cdn.example.com/acne-coat.jpg,https://www.awin1.com/cread.php?id=101,Outerwear,Menswear',
    'AW102,Silk Bias Midi Skirt,Reformation,248.00,USD,https://cdn.example.com/ref-skirt.jpg,https://www.awin1.com/cread.php?id=102,Skirts,Womenswear',
    'AW103,Signature Candle,Diptyque,72.00,USD,https://cdn.example.com/candle.jpg,https://www.awin1.com/cread.php?id=103,Home,Unisex',
    'AW104,Mystery Jacket,Mystery Brand,199.00,,https://cdn.example.com/mystery.jpg,https://www.awin1.com/cread.php?id=104,Jackets,Unisex',
  ].join('\n');

  const plainRes = parseAffiliateFeed({ format: 'awin', content: csv });
  assert.equal(plainRes.format, 'awin');
  assert.equal(plainRes.rows.length, 2);
  assert.equal(plainRes.skips.non_apparel, 1);
  assert.equal(plainRes.skips.currency_unknown, 1);
  assert.equal(plainRes.rows[0].brand, 'Acne Studios');
  assert.equal(plainRes.rows[0].currency, 'EUR');
  assert.equal(plainRes.rows[0].category, 'outerwear');
  assert.equal(plainRes.rows[1].brand, 'Reformation');
  assert.equal(plainRes.rows[1].currency, 'USD');
  assert.equal(plainRes.rows[1].category, 'bottoms');

  // Transparent gzip decompression
  const gzBuf = zlib.gzipSync(Buffer.from(csv, 'utf8'));
  const gzRes = parseAffiliateFeed({ format: 'awin', content: gzBuf });
  assert.equal(gzRes.rows.length, 2);
  assert.deepEqual(
    gzRes.rows.map((r) => r.external_id),
    ['AW101', 'AW102']
  );
});

test('Rakuten pipe-delimited feeds (headered and headerless LinkShare) parse properly', () => {
  const headeredPipe = [
    'product_id|product_name|brand_name|sale_price|currency|product_image_url|buy_url|primary_category|gender',
    'RK-1|Cashmere Turtleneck Sweater|Toteme|490.00|USD|https://cdn.example.com/toteme.jpg|https://click.linksynergy.com/1|Sweaters|Women',
    'RK-2|Leather Derby Shoes|Prada|920.00|EUR|https://cdn.example.com/prada.jpg|https://click.linksynergy.com/2|Shoes|Men',
  ].join('\n');

  const res1 = parseAffiliateFeed({ format: 'auto', content: headeredPipe, url: 'https://feeds.rakuten.com/catalog.txt' });
  assert.equal(res1.format, 'rakuten');
  assert.equal(res1.rows.length, 2);
  assert.equal(res1.rows[0].brand, 'Toteme');
  assert.equal(res1.rows[0].category, 'tops');
  assert.equal(res1.rows[0].gender, 'womenswear');
  assert.equal(res1.rows[1].brand, 'Prada');
  assert.equal(res1.rows[1].category, 'shoes');
  assert.equal(res1.rows[1].gender, 'menswear');

  // Headerless 26-column LinkShare pipe format (cols[0]=id, [1]=name, [3]=cat, [6]=img, [7]=buy_url, [12]=sale, [16]=brand, [25]=currency)
  const cols = new Array(26).fill('');
  cols[0] = 'LS-900';
  cols[1] = 'Merino Wool Polo Shirt';
  cols[3] = 'Menswear Tops';
  cols[6] = 'https://cdn.example.com/polo.jpg';
  cols[7] = 'https://click.linksynergy.com/ls-900';
  cols[12] = '165.00';
  cols[16] = 'Sunspel';
  cols[25] = 'GBP';
  const headerlessPipe = cols.join('|');

  const res2 = parseAffiliateFeed({ format: 'rakuten', content: headerlessPipe });
  assert.equal(res2.rows.length, 1);
  assert.equal(res2.rows[0].brand, 'Sunspel');
  assert.equal(res2.rows[0].currency, 'GBP');
  assert.equal(res2.rows[0].price, 165);
  assert.equal(res2.rows[0].gender, 'menswear');
});

test('Impact REST JSON parses and paginates with mocked fetch + handles missing creds and 429', async () => {
  const impactPayload = JSON.stringify({
    Items: [
      {
        Id: 'IMP-1',
        Name: 'Technical Nylon Trench Coat',
        Manufacturer: 'Stone Island',
        CurrentPrice: '980.00',
        Currency: 'USD',
        ImageUrl: 'https://cdn.example.com/si-trench.jpg',
        Url: 'https://goto.impact.com/si-trench',
        Category: 'Outerwear',
        Gender: 'Mens',
      },
      {
        Id: 'IMP-2',
        Name: 'Cotton Poplin Midi Dress',
        Brand: 'Ganni',
        OriginalPrice: '325.00',
        Currency: 'EUR',
        ImageUri: 'https://cdn.example.com/ganni-dress.jpg',
        TrackingUrl: 'https://goto.impact.com/ganni-dress',
        Category: 'Dresses',
      },
    ],
  });

  const parsed = parseAffiliateFeed({ format: 'impact', content: impactPayload });
  assert.equal(parsed.format, 'impact');
  assert.equal(parsed.rows.length, 2);
  assert.equal(parsed.rows[0].brand, 'Stone Island');
  assert.equal(parsed.rows[0].category, 'outerwear');
  assert.equal(parsed.rows[1].brand, 'Ganni');
  assert.equal(parsed.rows[1].category, 'dresses');
  assert.equal(parsed.rows[1].gender, 'womenswear');

  // Missing credentials returns skipped_missing_credentials cleanly
  const prevSid = process.env.IMPACT_ACCOUNT_SID;
  const prevTok = process.env.IMPACT_AUTH_TOKEN;
  delete process.env.IMPACT_ACCOUNT_SID;
  delete process.env.IMPACT_AUTH_TOKEN;
  try {
    const skipped = await fetchImpactCatalog({});
    assert.equal(skipped.status, 'skipped_missing_credentials');
    assert.equal(skipped.rows.length, 0);
  } finally {
    if (prevSid !== undefined) process.env.IMPACT_ACCOUNT_SID = prevSid;
    if (prevTok !== undefined) process.env.IMPACT_AUTH_TOKEN = prevTok;
  }

  // Mocked pagination across 2 pages
  let calls = 0;
  const paged = await fetchImpactCatalog(
    { accountSid: 'AC123', authToken: 'TOK', catalogId: 'CAT1' },
    {
      delayMs: 0,
      fetch: async (url) => {
        calls += 1;
        if (calls === 1) {
          assert.match(url, /Catalogs\/CAT1\/Items/);
          return new Response(
            JSON.stringify({
              Items: [JSON.parse(impactPayload).Items[0]],
              '@nextpageuri': '/Mediapartners/AC123/Catalogs/CAT1/Items?Page=2',
            }),
            { status: 200 }
          );
        }
        assert.match(url, /Page=2/);
        return new Response(
          JSON.stringify({ Items: [JSON.parse(impactPayload).Items[1]] }),
          { status: 200 }
        );
      },
    }
  );
  assert.equal(paged.status, 'ok');
  assert.equal(paged.rows.length, 2);

  // 429 stops cleanly
  const blocked = await fetchImpactCatalog(
    { accountSid: 'AC123', authToken: 'TOK', catalogId: 'CAT1' },
    { delayMs: 0, fetch: async () => new Response('Rate limited', { status: 429 }) }
  );
  assert.equal(blocked.status, 'blocked');
  assert.equal(blocked.httpStatus, 429);
  assert.equal(blocked.rows.length, 0);
});

test('CJ GraphQL JSON parses salePrice/price and paginates with mocked fetch', async () => {
  const cjPayload = JSON.stringify({
    data: {
      shoppingProducts: {
        totalCount: 2,
        count: 2,
        resultList: [
          {
            id: 'CJ-1',
            title: 'Relaxed Linen Trousers',
            brand: 'Massimo Dutti',
            link: 'https://www.dpbolvw.net/click-1',
            imageLink: 'https://cdn.example.com/md-trousers.jpg',
            productType: 'Trousers',
            price: { amount: '129.00', currency: 'EUR' },
            salePrice: { amount: '89.00', currency: 'EUR' },
            gender: 'male',
          },
        ],
      },
    },
  });

  const parsed = parseAffiliateFeed({ format: 'auto', content: cjPayload });
  assert.equal(parsed.format, 'cj');
  assert.equal(parsed.rows.length, 1);
  assert.equal(parsed.rows[0].price, 89);
  assert.equal(parsed.rows[0].currency, 'EUR');
  assert.equal(parsed.rows[0].brand, 'Massimo Dutti');
  assert.equal(parsed.rows[0].category, 'bottoms');
  assert.equal(parsed.rows[0].gender, 'menswear');

  const prevTok = process.env.CJ_API_TOKEN;
  const prevPub = process.env.CJ_PUBLISHER_ID;
  delete process.env.CJ_API_TOKEN;
  delete process.env.CJ_PUBLISHER_ID;
  try {
    const skipped = await fetchCjCatalog({});
    assert.equal(skipped.status, 'skipped_missing_credentials');
  } finally {
    if (prevTok !== undefined) process.env.CJ_API_TOKEN = prevTok;
    if (prevPub !== undefined) process.env.CJ_PUBLISHER_ID = prevPub;
  }

  const live = await fetchCjCatalog(
    { apiToken: 'tok', publisherId: 'pub123' },
    {
      delayMs: 0,
      fetch: async () => new Response(cjPayload, { status: 200 }),
    }
  );
  assert.equal(live.status, 'ok');
  assert.equal(live.rows.length, 1);
});

test('Partnerize / Google Shopping RSS and Atom XML feeds parse cleanly', () => {
  const googleRss = `<?xml version="1.0" encoding="UTF-8"?>
  <rss version="2.0" xmlns:g="http://base.google.com/ns/1.0">
    <channel>
      <item>
        <g:id>PZ-10</g:id>
        <g:title>Tailored Double-Breasted Blazer</g:title>
        <g:brand>COS</g:brand>
        <g:price>225.00 USD</g:price>
        <g:image_link>https://cdn.example.com/cos-blazer.jpg</g:image_link>
        <link>https://prf.hn/click/pz-10</link>
        <g:product_type>Outerwear &gt; Blazers</g:product_type>
        <g:gender>female</g:gender>
      </item>
    </channel>
  </rss>`;

  const rssRes = parseAffiliateFeed({ format: 'partnerize', content: googleRss });
  assert.equal(rssRes.rows.length, 1);
  assert.equal(rssRes.rows[0].brand, 'COS');
  assert.equal(rssRes.rows[0].price, 225);
  assert.equal(rssRes.rows[0].currency, 'USD');
  assert.equal(rssRes.rows[0].category, 'outerwear');
  assert.equal(rssRes.rows[0].gender, 'womenswear');

  const atomXml = `<?xml version="1.0" encoding="UTF-8"?>
  <feed xmlns="http://www.w3.org/2005/Atom" xmlns:g="http://base.google.com/ns/1.0">
    <entry>
      <g:id>AT-20</g:id>
      <title>Suede Loafer</title>
      <g:brand>ASOS Design</g:brand>
      <g:price>95.00 GBP</g:price>
      <g:image_link>https://cdn.example.com/asos-loafer.jpg</g:image_link>
      <link href="https://prf.hn/click/at-20" />
      <g:product_type>Shoes</g:product_type>
      <g:gender>men</g:gender>
    </entry>
  </feed>`;

  const atomRes = parseAffiliateFeed({ format: 'google_xml', content: atomXml });
  assert.equal(atomRes.rows.length, 1);
  assert.equal(atomRes.rows[0].brand, 'ASOS Design');
  assert.equal(atomRes.rows[0].currency, 'GBP');
  assert.equal(atomRes.rows[0].category, 'shoes');
  assert.equal(atomRes.rows[0].gender, 'menswear');
});

test('Admitad YML XML supports multi-brand rows and RUR->RUB, UZS, USD, EUR currencies', () => {
  const yml = `<?xml version="1.0" encoding="UTF-8"?>
  <yml_catalog date="2026-12-05 12:00">
    <shop>
      <categories>
        <category id="1">Куртки и пальто</category>
        <category id="2">Кроссовки</category>
        <category id="3">Платья</category>
      </categories>
      <offers>
        <offer id="ADM-1" available="true">
          <url>https://ad.admitad.com/g/1</url>
          <price>14990</price>
          <currencyId>RUR</currencyId>
          <categoryId>1</categoryId>
          <picture>https://cdn.lamoda.ru/coat.jpg</picture>
          <vendor>Mango</vendor>
          <name>Пальто шерстяное</name>
          <param name="Пол">Женский</param>
        </offer>
        <offer id="ADM-2" available="true">
          <url>https://ad.admitad.com/g/2</url>
          <price>1250000</price>
          <currencyId>UZS</currencyId>
          <categoryId>2</categoryId>
          <picture>https://cdn.example.uz/nike.jpg</picture>
          <vendor>Nike</vendor>
          <typePrefix>Кроссовки</typePrefix>
          <model>Air Max 90</model>
          <param name="Пол">Мужской</param>
        </offer>
        <offer id="ADM-3" available="true">
          <url>https://ad.admitad.com/g/3</url>
          <price>180</price>
          <currencyId>USD</currencyId>
          <categoryId>3</categoryId>
          <picture>https://cdn.example.com/zara-dress.jpg</picture>
          <vendor>Zara</vendor>
          <name>Satin Midi Dress</name>
        </offer>
        <offer id="ADM-4" available="true">
          <url>https://ad.admitad.com/g/4</url>
          <price>140</price>
          <currencyId>EUR</currencyId>
          <categoryId>1</categoryId>
          <picture>https://cdn.example.com/hugo-jacket.jpg</picture>
          <vendor>Hugo Boss</vendor>
          <name>Quilted Bomber Jacket</name>
          <param name="gender">men</param>
        </offer>
      </offers>
    </shop>
  </yml_catalog>`;

  const res = parseAffiliateFeed({ format: 'auto', content: yml });
  assert.equal(res.format, 'admitad');
  assert.equal(res.rows.length, 4);

  const byId = Object.fromEntries(res.rows.map((r) => [r.external_id, r]));
  assert.equal(byId['ADM-1'].brand, 'Mango');
  assert.equal(byId['ADM-1'].currency, 'RUB');
  assert.equal(byId['ADM-1'].gender, 'womenswear');

  assert.equal(byId['ADM-2'].brand, 'Nike');
  assert.equal(byId['ADM-2'].currency, 'UZS');
  assert.equal(byId['ADM-2'].name, 'Кроссовки Nike Air Max 90');
  assert.equal(byId['ADM-2'].gender, 'menswear');

  assert.equal(byId['ADM-3'].brand, 'Zara');
  assert.equal(byId['ADM-3'].currency, 'USD');
  assert.equal(byId['ADM-3'].category, 'dresses');
  assert.equal(byId['ADM-3'].gender, 'womenswear');

  assert.equal(byId['ADM-4'].brand, 'Hugo Boss');
  assert.equal(byId['ADM-4'].currency, 'EUR');
  assert.equal(byId['ADM-4'].category, 'outerwear');
  assert.equal(byId['ADM-4'].gender, 'menswear');
});

test('fetchAffiliateFeedUrl handles gzipped payloads and stops cleanly on 403', async () => {
  const gz = zlib.gzipSync(
    Buffer.from(
      'aw_product_id,product_name,brand_name,search_price,currency,merchant_image_url,aw_deep_link\n1,Linen Shirt,Cos,79,EUR,https://cdn.example.com/s.jpg,https://example.com/s',
      'utf8'
    )
  );
  const okRes = await fetchAffiliateFeedUrl('https://feeds.example.com/feed.csv.gz', {
    fetch: async () => new Response(gz, { status: 200 }),
  });
  assert.equal(okRes.status, 'ok');
  assert.match(okRes.content, /Linen Shirt/);

  const blocked = await fetchAffiliateFeedUrl('https://feeds.example.com/blocked.csv', {
    fetch: async () => new Response('Forbidden', { status: 403 }),
  });
  assert.equal(blocked.status, 'blocked');
  assert.equal(blocked.httpStatus, 403);
  assert.equal(blocked.content, null);
});

test('brandFilter selectively keeps requested brands from multi-brand hub feeds and increments skips.brand_filtered', async () => {
  const multiBrandHubCsv = [
    'aw_product_id,product_name,brand_name,search_price,currency,merchant_image_url,aw_deep_link,merchant_category,gender',
    'FF-1,Cashmere Storm System Coat,Loro Piana,3850.00,USD,https://cdn.farfetch.com/lp-coat.jpg,https://www.awin1.com/cread.php?id=ff1,Outerwear,Menswear',
    'FF-2,Polo Bear Merino Sweater,Ralph Lauren,398.00,USD,https://cdn.farfetch.com/rl-sweater.jpg,https://www.awin1.com/cread.php?id=ff2,Sweaters,Menswear',
    'FF-3,Intrecciato Leather Loafers,Bottega Veneta,1150.00,EUR,https://cdn.farfetch.com/bv-loafers.jpg,https://www.awin1.com/cread.php?id=ff3,Shoes,Menswear',
    'FF-4,Silk Midi Dress,Massimo Dutti,169.00,EUR,https://cdn.farfetch.com/md-dress.jpg,https://www.awin1.com/cread.php?id=ff4,Dresses,Womenswear',
  ].join('\n');

  const filtered = parseAffiliateFeed({
    format: 'awin',
    content: multiBrandHubCsv,
    source: 'affiliate_farfetch',
    brandFilter: 'Loro Piana,Ralph Lauren',
  });

  assert.equal(filtered.rows.length, 2);
  assert.equal(filtered.skips.brand_filtered, 2);
  assert.deepEqual(
    filtered.rows.map((r) => r.brand),
    ['Loro Piana', 'Ralph Lauren']
  );

  // Also works case-insensitively and via Impact/CJ API paginators
  const impactFiltered = await fetchImpactCatalog(
    { accountSid: 'AC123', authToken: 'TOK', catalogId: 'CAT1', brandFilter: ['Loro Piana'] },
    {
      delayMs: 0,
      fetch: async () =>
        new Response(
          JSON.stringify({
            Items: [
              {
                Id: 'I1',
                Name: 'Vicuna Scarf Jacket',
                Manufacturer: 'loro piana',
                CurrentPrice: '4200.00',
                Currency: 'USD',
                ImageUrl: 'https://cdn.mytheresa.com/lp.jpg',
                Url: 'https://goto.impact.com/lp',
                Category: 'Outerwear',
              },
              {
                Id: 'I2',
                Name: 'Nylon Overshirt',
                Manufacturer: 'Stone Island',
                CurrentPrice: '490.00',
                Currency: 'USD',
                ImageUrl: 'https://cdn.mytheresa.com/si.jpg',
                Url: 'https://goto.impact.com/si',
                Category: 'Outerwear',
              },
            ],
          }),
          { status: 200 }
        ),
    }
  );
  assert.equal(impactFiltered.status, 'ok');
  assert.equal(impactFiltered.rows.length, 1);
  assert.equal(impactFiltered.rows[0].brand, 'loro piana');
  assert.equal(impactFiltered.skips.brand_filtered, 1);
});

test('AFFILIATE_HUB_PRESETS, getAffiliateHubPreset, and listAffiliateHubPresets expose all 8 resale and mass-market hubs', () => {
  const expectedSlugs = [
    'zalando',
    'lamoda',
    'asos',
    'nordstrom',
    'farfetch-pre-owned',
    'fashionphile',
    'vestiaire-collective',
    'the-realreal',
  ];

  const all = listAffiliateHubPresets();
  assert.equal(all.length, 8);
  assert.deepEqual(Object.keys(AFFILIATE_HUB_PRESETS).sort(), [...expectedSlugs].sort());

  for (const slug of expectedSlugs) {
    const preset = getAffiliateHubPreset(slug.toUpperCase());
    assert.ok(preset, `expected preset for ${slug}`);
    assert.equal(preset.slug, slug);
    assert.ok(preset.name);
    assert.ok(preset.network);
    assert.ok(preset.feedFormat);
    assert.ok(preset.envUrlKey);
    assert.match(preset.signupUrl, /^https:\/\//);
    assert.ok(preset.defaultSource.startsWith('affiliate_'));
    assert.ok(Array.isArray(preset.coversBrands) && preset.coversBrands.length > 0);
  }

  assert.equal(getAffiliateHubPreset('non-existent-hub'), null);
});

