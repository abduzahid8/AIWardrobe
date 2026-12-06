import zlib from 'node:zlib';
import { parse as parseCsvSync } from 'csv-parse/sync';
import { XMLParser } from 'fast-xml-parser';
import {
  deduplicateRows,
  isBlockedHttpStatus,
  matchesBrandFilter,
  normalizeCatalogRow,
  parseBrandFilterList,
  politeFetch,
  sleep,
} from '../normalizer.mjs';

const DEFAULT_TIMEOUT_MS = 20000;
const DEFAULT_DELAY_MS = 350;

export const AFFILIATE_HUB_PRESETS = {
  zalando: {
    slug: 'zalando',
    name: 'Zalando',
    network: 'awin',
    feedFormat: 'awin_csv',
    envUrlKey: 'AWIN_FEED_URLS',
    signupUrl: 'https://www.awin.com/gb/publishers',
    defaultSource: 'affiliate_zalando',
    coversBrands: ['massimo-dutti', 'zara', 'cos', 'mango', 'uniqlo', 'hm', 'hugo-boss', 'ralph-lauren'],
    notes: 'European mega-retailer carrying Massimo Dutti, COS, Mango, HUGO BOSS, Ralph Lauren, and Adidas/Nike.',
  },
  lamoda: {
    slug: 'lamoda',
    name: 'Lamoda',
    network: 'admitad',
    feedFormat: 'admitad_yml_xml',
    envUrlKey: 'ADMITAD_FEED_URLS',
    signupUrl: 'https://www.admitad.com/publishers/',
    defaultSource: 'affiliate_lamoda',
    coversBrands: ['massimo-dutti', 'zara', 'mango', 'uniqlo', 'hugo-boss', 'ralph-lauren'],
    notes: 'CIS/Central Asia mega-retailer YML XML feed (RUB/UZS) covering Massimo Dutti, Mango, HUGO BOSS, and Ralph Lauren.',
  },
  asos: {
    slug: 'asos',
    name: 'ASOS',
    network: 'awin',
    feedFormat: 'awin_csv',
    envUrlKey: 'AWIN_FEED_URLS',
    signupUrl: 'https://www.awin.com/gb/publishers',
    defaultSource: 'affiliate_asos',
    coversBrands: ['mango', 'hugo-boss', 'ralph-lauren', 'nike', 'adidas'],
    notes: 'Global high-street hub carrying Mango, HUGO BOSS, Polo Ralph Lauren, Nike, and adidas via Awin CSV.',
  },
  nordstrom: {
    slug: 'nordstrom',
    name: 'Nordstrom',
    network: 'rakuten',
    feedFormat: 'rakuten_tsv_xml',
    envUrlKey: 'RAKUTEN_FEED_URLS',
    signupUrl: 'https://rakutenadvertising.com/publishers/',
    defaultSource: 'affiliate_nordstrom',
    coversBrands: ['hugo-boss', 'mango', 'ralph-lauren', 'burberry', 'moncler'],
    notes: 'US department store hub on Rakuten Advertising covering HUGO BOSS, Mango, Ralph Lauren, Burberry, and designer menswear/womenswear.',
  },
  'farfetch-pre-owned': {
    slug: 'farfetch-pre-owned',
    name: 'Farfetch Pre-Owned',
    network: 'impact',
    feedFormat: 'impact_rest_json',
    envUrlKey: 'IMPACT_ACCOUNT_SID',
    signupUrl: 'https://impact.com/publishers/',
    defaultSource: 'affiliate_farfetch-pre-owned',
    coversBrands: ['louis-vuitton', 'chanel', 'hermes', 'loro-piana', 'gucci', 'prada'],
    notes: 'Authenticated pre-owned luxury bags, shoes, and ready-to-wear (Louis Vuitton, Chanel, Hermès) via Impact Catalog API.',
  },
  fashionphile: {
    slug: 'fashionphile',
    name: 'FASHIONPHILE',
    network: 'rakuten',
    feedFormat: 'rakuten_tsv_xml',
    envUrlKey: 'RAKUTEN_FEED_URLS',
    signupUrl: 'https://rakutenadvertising.com/publishers/',
    defaultSource: 'affiliate_fashionphile',
    coversBrands: ['louis-vuitton', 'chanel', 'hermes', 'bottega-veneta', 'saint-laurent'],
    notes: 'Authenticated ultra-luxury resale (Louis Vuitton, Chanel, Hermès) via Rakuten Advertising feeds.',
  },
  'vestiaire-collective': {
    slug: 'vestiaire-collective',
    name: 'Vestiaire Collective',
    network: 'awin',
    feedFormat: 'awin_csv',
    envUrlKey: 'AWIN_FEED_URLS',
    signupUrl: 'https://www.awin.com/gb/publishers',
    defaultSource: 'affiliate_vestiaire-collective',
    coversBrands: ['louis-vuitton', 'chanel', 'hermes', 'loro-piana', 'brunello-cucinelli', 'massimo-dutti', 'cos'],
    notes: 'Global authenticated pre-owned marketplace carrying Louis Vuitton, Chanel, Hermès ready-to-wear, shoes, and luxury apparel.',
  },
  'the-realreal': {
    slug: 'the-realreal',
    name: 'The RealReal',
    network: 'impact',
    feedFormat: 'impact_rest_json',
    envUrlKey: 'IMPACT_ACCOUNT_SID',
    signupUrl: 'https://impact.com/publishers/',
    defaultSource: 'affiliate_the-realreal',
    coversBrands: ['louis-vuitton', 'chanel', 'hermes', 'loro-piana', 'zegna', 'ralph-lauren'],
    notes: 'Authenticated luxury consignment (Louis Vuitton, Chanel, Hermès apparel & footwear) via Impact Catalog API.',
  },
};

export function getAffiliateHubPreset(slug) {
  if (!slug) return null;
  const key = String(slug).trim().toLowerCase();
  return AFFILIATE_HUB_PRESETS[key] || null;
}

export function listAffiliateHubPresets() {
  return Object.values(AFFILIATE_HUB_PRESETS);
}

function maybeGunzipToUtf8(content) {
  if (content === null || content === undefined) return '';
  if (Buffer.isBuffer(content) || content instanceof Uint8Array) {
    const buf = Buffer.isBuffer(content) ? content : Buffer.from(content);
    if (buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b) {
      return zlib.gunzipSync(buf).toString('utf8');
    }
    return buf.toString('utf8');
  }
  return String(content);
}

function normalizeHeaderKey(h) {
  return String(h || '')
    .replace(/^\uFEFF/, '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_');
}

function getField(record, keys) {
  if (!record || typeof record !== 'object') return '';
  for (const key of keys) {
    if (record[key] !== undefined && record[key] !== null && String(record[key]).trim() !== '') {
      return String(record[key]).trim();
    }
  }
  return '';
}

function splitPriceAndCurrency(rawPrice, rawCurrency) {
  const priceStr = String(rawPrice || '').trim();
  const curStr = String(rawCurrency || '').trim().toUpperCase();
  if (curStr) return { price: priceStr, currency: curStr };

  const match = priceStr.match(/^([\d.,\s]+)\s+([A-Za-z]{3})$/);
  if (match) {
    return { price: match[1].trim(), currency: match[2].toUpperCase() };
  }
  const prefixMatch = priceStr.match(/^([A-Za-z]{3})\s+([\d.,\s]+)$/);
  if (prefixMatch) {
    return { price: prefixMatch[2].trim(), currency: prefixMatch[1].toUpperCase() };
  }
  return { price: priceStr, currency: '' };
}

function detectFormat(format, contentStr, url = '') {
  const f = String(format || '').trim().toLowerCase();
  if (f && f !== 'auto') return f;

  const trimmed = contentStr.trimStart();
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    if (/"shoppingProducts"\s*:/.test(trimmed)) return 'cj';
    return 'impact';
  }
  if (trimmed.startsWith('<')) {
    if (/<yml_catalog\b/i.test(trimmed)) return 'admitad';
    if (/<merchandiser\b/i.test(trimmed)) return 'rakuten';
    return 'google_xml';
  }

  const firstLine = trimmed.split(/\r?\n/, 1)[0] || '';
  if (firstLine.includes('|') || firstLine.includes('\t')) return 'rakuten';
  if (/rakuten/i.test(url)) return 'rakuten';
  if (/partnerize/i.test(url)) return 'partnerize';
  return 'awin';
}

function parseDelimitedRecords(text, forcedDelimiter = null) {
  const firstLine = text.trimStart().split(/\r?\n/, 1)[0] || '';
  const delimiter =
    forcedDelimiter ||
    (firstLine.includes('|') ? '|' : firstLine.includes('\t') ? '\t' : ',');

  // Check if headerless Rakuten LinkShare pipe feed (starts with numeric/SKU ID and no known header names)
  const firstCols = firstLine.split(delimiter).map((c) => c.trim().toLowerCase());
  const looksLikeHeader = firstCols.some((c) =>
    /^(product_?name|title|name|aw_product_id|product_?id|price|search_price|retail_price|brand|brand_name|merchant_name|image_url|aw_deep_link)$/.test(
      c.replace(/[\s-]+/g, '_')
    )
  );

  if (!looksLikeHeader && delimiter === '|' && firstCols.length >= 17) {
    const rawRows = parseCsvSync(text, {
      delimiter,
      columns: false,
      skip_empty_lines: true,
      trim: true,
      relax_column_count: true,
      relax_quotes: true,
    });
    return rawRows.map((cols) => ({
      product_id: cols[0] || '',
      product_name: cols[1] || '',
      sku: cols[2] || '',
      primary_category: cols[3] || '',
      secondary_category: cols[4] || '',
      product_url: cols[5] || '',
      product_image_url: cols[6] || '',
      buy_url: cols[7] || '',
      short_product_description: cols[8] || '',
      long_product_description: cols[9] || '',
      sale_price: cols[12] || '',
      retail_price: cols[13] || '',
      brand: cols[16] || '',
      currency: cols[25] || '',
    }));
  }

  return parseCsvSync(text, {
    delimiter,
    columns: (headers) => headers.map(normalizeHeaderKey),
    skip_empty_lines: true,
    trim: true,
    relax_column_count: true,
    relax_quotes: true,
  });
}

function mapDelimitedRecord(rec) {
  const rawPrice = getField(rec, [
    'sale_price',
    'search_price',
    'store_price',
    'display_price',
    'retail_price',
    'price',
  ]);
  const rawCurrency = getField(rec, ['currency', 'currency_code', 'price_currency']);
  const { price, currency } = splitPriceAndCurrency(rawPrice, rawCurrency);

  return {
    external_id: getField(rec, [
      'aw_product_id',
      'merchant_product_id',
      'product_id',
      'item_id',
      'sku',
      'id',
    ]),
    name: getField(rec, ['product_name', 'title', 'name', 'model']),
    brand: getField(rec, [
      'brand_name',
      'brand',
      'manufacturer_name',
      'manufacturer',
      'vendor',
      'merchant_name',
    ]),
    price,
    currency,
    image_url: getField(rec, [
      'merchant_image_url',
      'aw_image_url',
      'large_image',
      'product_image_url',
      'image_link',
      'image_url',
      'image',
    ]),
    source_url: getField(rec, [
      'aw_deep_link',
      'buy_url',
      'deep_link',
      'merchant_deep_link',
      'product_url',
      'link_url',
      'link',
      'url',
    ]),
    category: getField(rec, [
      'merchant_category',
      'category_name',
      'primary_category',
      'secondary_category',
      'product_type',
      'google_product_category',
      'category',
    ]),
    description: getField(rec, [
      'description',
      'long_product_description',
      'short_product_description',
      'product_short_description',
    ]),
    gender: getField(rec, ['gender', 'fashion_suitable_for', 'suitable_for']),
  };
}

function flattenXmlNode(obj) {
  const out = {};
  const visit = (node) => {
    if (node === null || node === undefined) return;
    if (Array.isArray(node)) {
      for (const el of node) visit(el);
      return;
    }
    if (typeof node !== 'object') return;
    for (const [k, v] of Object.entries(node)) {
      if (k.startsWith('@_')) {
        const attrKey = k.slice(2).toLowerCase();
        if (!out[attrKey] && (typeof v === 'string' || typeof v === 'number')) {
          out[attrKey] = String(v);
        }
        continue;
      }
      const key = (k.includes(':') ? k.split(':').pop() : k).toLowerCase();
      if (typeof v === 'string' || typeof v === 'number') {
        out[key] = String(v);
      } else if (Array.isArray(v)) {
        const firstPrim = v.find((el) => typeof el === 'string' || typeof el === 'number');
        if (firstPrim !== undefined) {
          out[key] = String(firstPrim);
        } else {
          visit(v);
        }
      } else if (v && typeof v === 'object') {
        if ('#text' in v && (typeof v['#text'] === 'string' || typeof v['#text'] === 'number')) {
          out[key] = String(v['#text']);
        }
        if (v['@_href'] && key === 'link') {
          out.link = String(v['@_href']);
        }
        visit(v);
      }
    }
  };
  visit(obj);
  return out;
}

function parseGoogleOrPartnerizeXml(text) {
  const parser = new XMLParser({
    ignoreAttributes: false,
    attributeNamePrefix: '@_',
    isArray: (name) => name === 'item' || name === 'entry' || name === 'product',
  });
  const doc = parser.parse(text);

  let items = [];
  if (doc?.rss?.channel?.item) {
    items = doc.rss.channel.item;
  } else if (doc?.feed?.entry) {
    items = doc.feed.entry;
  } else if (doc?.products?.product) {
    items = doc.products.product;
  } else if (doc?.merchandiser?.product) {
    items = doc.merchandiser.product;
  }
  if (!Array.isArray(items)) items = items ? [items] : [];

  return items.map((item) => {
    const f = flattenXmlNode(item);
    const { price, currency } = splitPriceAndCurrency(
      f.sale_price || f.price || f.retail_price || '',
      f.currency || ''
    );
    return {
      external_id: f.id || f.product_id || f.sku || '',
      name: f.title || f.name || f.product_name || '',
      brand: f.brand || f.manufacturer || f.vendor || '',
      price,
      currency,
      image_url: f.image_link || f.image_url || f.image || '',
      source_url: f.deep_link || f.buy_url || f.link || f.url || '',
      category: f.product_type || f.google_product_category || f.category || '',
      description: f.description || '',
      gender: f.gender || '',
    };
  });
}

function parseAdmitadYml(text) {
  const parser = new XMLParser({
    ignoreAttributes: false,
    attributeNamePrefix: '@_',
    isArray: (name) => name === 'category' || name === 'offer' || name === 'picture' || name === 'param',
  });
  const doc = parser.parse(text);
  const shop = doc?.yml_catalog?.shop || {};

  const categoryMap = new Map();
  const categories = shop?.categories?.category || [];
  for (const cat of categories) {
    if (!cat) continue;
    const id = String(cat['@_id'] ?? '').trim();
    const label = String(cat['#text'] ?? cat ?? '').trim();
    if (id && label) categoryMap.set(id, label);
  }

  const offers = shop?.offers?.offer || [];
  return offers.map((offer) => {
    const categoryId = String(offer.categoryId ?? '').trim();
    const categoryName = categoryMap.get(categoryId) || '';

    let gender = '';
    const params = Array.isArray(offer.param) ? offer.param : offer.param ? [offer.param] : [];
    for (const p of params) {
      const pName = String(p?.['@_name'] || '').trim().toLowerCase();
      const pVal = String(p?.['#text'] ?? p ?? '').trim();
      if (/^(пол|gender|sex)$/i.test(pName) && pVal) {
        gender = pVal;
      }
    }

    const pictures = Array.isArray(offer.picture) ? offer.picture : offer.picture ? [offer.picture] : [];
    const imageUrl = String(pictures[0] || '').trim();
    const vendor = String(offer.vendor || '').trim();
    const name =
      String(offer.name || '').trim() ||
      [offer.typePrefix, vendor, offer.model].filter(Boolean).map((s) => String(s).trim()).join(' ');

    let rawCurrency = String(offer.currencyId || '').trim().toUpperCase();
    if (rawCurrency === 'RUR') rawCurrency = 'RUB';

    return {
      external_id: String(offer['@_id'] ?? offer.id ?? '').trim(),
      name,
      brand: vendor,
      price: offer.price,
      currency: rawCurrency,
      image_url: imageUrl,
      source_url: String(offer.url || '').trim(),
      category: categoryName,
      description: String(offer.description || '').trim(),
      gender,
    };
  });
}

function parseImpactJson(text) {
  const payload = JSON.parse(text);
  const items = Array.isArray(payload)
    ? payload
    : Array.isArray(payload?.Items)
      ? payload.Items
      : Array.isArray(payload?.items)
        ? payload.items
        : [];

  return items.map((item) => ({
    external_id: item.Id || item.CatalogItemId || item.id || '',
    name: item.Name || item.Title || item.name || '',
    brand: item.Manufacturer || item.Brand || item.brand || '',
    price: item.CurrentPrice ?? item.OriginalPrice ?? item.Price ?? item.price,
    currency: item.Currency || item.currency || '',
    image_url: item.ImageUrl || item.ImageUri || item.imageUrl || item.image_url || '',
    source_url: item.Url || item.TrackingUrl || item.url || '',
    category: [item.Category, item.SubCategory].filter(Boolean).join(' '),
    description: item.Description || item.description || '',
    gender: item.Gender || item.gender || '',
    tags: Array.isArray(item.Labels) ? item.Labels : [],
  }));
}

function parseCjJson(text) {
  const payload = JSON.parse(text);
  const items = Array.isArray(payload)
    ? payload
    : payload?.data?.shoppingProducts?.resultList ||
      payload?.shoppingProducts?.resultList ||
      payload?.resultList ||
      payload?.products ||
      [];

  return items.map((item) => {
    const saleAmt = item?.salePrice?.amount;
    const baseAmt = item?.price?.amount ?? item?.price;
    const price = saleAmt !== undefined && saleAmt !== null && Number(saleAmt) > 0 ? saleAmt : baseAmt;
    const currency = item?.salePrice?.currency || item?.price?.currency || item?.currency || '';

    return {
      external_id: item.id || item.catalogId || '',
      name: item.title || item.name || '',
      brand: item.brand || item.advertiserName || '',
      price,
      currency,
      image_url: item.imageLink || item.imageUrl || item.image_url || '',
      source_url: item.link || item.clickUrl || item.url || '',
      category: item.productType || item.googleProductCategory || item.category || '',
      description: item.description || '',
      gender: item.gender || item.targetGender || '',
    };
  });
}

/**
 * Parses an affiliate product feed across Awin, Rakuten, Impact, CJ, Partnerize/Google XML,
 * and Admitad YML schemas, preserving per-row brand/vendor names and Gate F currency honesty.
 */
export function parseAffiliateFeed({
  format = 'auto',
  content,
  url = '',
  source,
  defaultBrand = '',
  declaredCurrency = null,
  defaultGender = null,
  brandFilter = null,
  maxItems = 5000,
  skips: externalSkips,
  now,
} = {}) {
  const skips = externalSkips || {
    non_apparel: 0,
    currency_unknown: 0,
    invalid_price: 0,
    invalid_image: 0,
    invalid_source_url: 0,
    missing_name: 0,
    brand_filtered: 0,
  };

  const text = maybeGunzipToUtf8(content);
  if (!text || !text.trim()) {
    return { format: format || 'unknown', rows: [], skips, totalParsed: 0 };
  }

  const resolvedFormat = detectFormat(format, text, url);
  const effectiveSource = source || `affiliate_${resolvedFormat}`;

  let rawItems = [];
  if (resolvedFormat === 'admitad') {
    rawItems = parseAdmitadYml(text);
  } else if (resolvedFormat === 'google_xml' || (resolvedFormat === 'partnerize' && text.trimStart().startsWith('<'))) {
    rawItems = parseGoogleOrPartnerizeXml(text);
  } else if (resolvedFormat === 'rakuten' && text.trimStart().startsWith('<')) {
    rawItems = parseGoogleOrPartnerizeXml(text);
  } else if (resolvedFormat === 'impact') {
    rawItems = parseImpactJson(text);
  } else if (resolvedFormat === 'cj') {
    rawItems = parseCjJson(text);
  } else if (resolvedFormat === 'rakuten') {
    rawItems = parseDelimitedRecords(text).map(mapDelimitedRecord);
  } else {
    // awin, partnerize CSV, or generic CSV
    rawItems = parseDelimitedRecords(text).map(mapDelimitedRecord);
  }

  const rows = [];
  const cap = Math.max(1, Number(maxItems || 5000));
  const ts = now || new Date().toISOString();
  const filterTokens = parseBrandFilterList(brandFilter);

  for (let i = 0; i < rawItems.length && rows.length < cap; i++) {
    const raw = rawItems[i];
    if (filterTokens.length > 0 && !matchesBrandFilter(raw.brand || defaultBrand, filterTokens)) {
      skips.brand_filtered = (skips.brand_filtered || 0) + 1;
      continue;
    }
    const row = normalizeCatalogRow(
      {
        ...raw,
        source: effectiveSource,
        sort_order: rows.length * 10,
      },
      {
        declaredCurrency,
        source: effectiveSource,
        defaultBrand,
        defaultGender,
        now: ts,
        sortOrder: rows.length * 10,
      },
      skips
    );
    if (row) rows.push(row);
  }

  return {
    format: resolvedFormat,
    rows: deduplicateRows(rows),
    skips,
    totalParsed: rawItems.length,
  };
}

/**
 * Fetches an affiliate feed URL with transparent gzip decompression and polite bot headers.
 */
export async function fetchAffiliateFeedUrl(url, options = {}) {
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  try {
    const res = await politeFetch(url, {
      ...options,
      timeoutMs,
      accept: 'application/xml, text/xml, text/csv, text/plain, application/json, */*',
    });

    if (isBlockedHttpStatus(res.status)) {
      return { status: 'blocked', httpStatus: res.status, content: null, url };
    }
    if (!res.ok) {
      return { status: 'error', httpStatus: res.status, content: null, url, error: `HTTP ${res.status}` };
    }

    const buf = Buffer.from(await res.arrayBuffer());
    const content = maybeGunzipToUtf8(buf);
    return {
      status: 'ok',
      httpStatus: res.status,
      content,
      url,
    };
  } catch (err) {
    return {
      status: 'error',
      httpStatus: 0,
      content: null,
      url,
      error: err?.message || String(err),
    };
  }
}

/**
 * Live paginator for Impact Mediapartners Catalog Items REST API.
 * Reads credentials from `config` or `IMPACT_ACCOUNT_SID` / `IMPACT_AUTH_TOKEN`.
 */
export async function fetchImpactCatalog(config = {}, options = {}) {
  const accountSid = config.accountSid || process.env.IMPACT_ACCOUNT_SID;
  const authToken = config.authToken || process.env.IMPACT_AUTH_TOKEN;
  const catalogId = config.catalogId || process.env.IMPACT_CATALOG_ID;
  const maxItems = Math.max(1, Number(options.maxItems ?? config.maxItems ?? 500));
  const delayMs = options.delayMs ?? DEFAULT_DELAY_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const source = config.source || options.source || 'affiliate_impact';
  const brandFilter = options.brandFilter ?? config.brandFilter ?? null;

  const skips = {
    non_apparel: 0,
    currency_unknown: 0,
    invalid_price: 0,
    invalid_image: 0,
    invalid_source_url: 0,
    missing_name: 0,
    brand_filtered: 0,
  };

  if (!accountSid || !authToken) {
    return {
      status: 'skipped_missing_credentials',
      rows: [],
      skips,
      error: 'Missing IMPACT_ACCOUNT_SID or IMPACT_AUTH_TOKEN',
    };
  }

  const authHeader = `Basic ${Buffer.from(`${accountSid}:${authToken}`).toString('base64')}`;
  const catalogIds = [];

  if (catalogId) {
    catalogIds.push(String(catalogId));
  } else {
    const catRes = await politeFetch(
      `https://api.impact.com/Mediapartners/${encodeURIComponent(accountSid)}/Catalogs`,
      {
        ...options,
        timeoutMs,
        headers: { Authorization: authHeader, Accept: 'application/json' },
      }
    );
    if (isBlockedHttpStatus(catRes.status)) {
      return { status: 'blocked', httpStatus: catRes.status, rows: [], skips };
    }
    if (!catRes.ok) {
      return { status: 'error', httpStatus: catRes.status, rows: [], skips, error: `HTTP ${catRes.status}` };
    }
    const catPayload = await catRes.json();
    const cats = Array.isArray(catPayload?.Catalogs) ? catPayload.Catalogs : [];
    for (const c of cats) {
      if (c?.Id) catalogIds.push(String(c.Id));
    }
  }

  if (catalogIds.length === 0) {
    return { status: 'ok', httpStatus: 200, rows: [], skips };
  }

  const allRows = [];
  for (const catId of catalogIds) {
    if (allRows.length >= maxItems) break;
    let nextUrl = `https://api.impact.com/Mediapartners/${encodeURIComponent(accountSid)}/Catalogs/${encodeURIComponent(catId)}/Items?PageSize=100`;

    while (nextUrl && allRows.length < maxItems) {
      await sleep(delayMs);
      const res = await politeFetch(nextUrl, {
        ...options,
        timeoutMs,
        headers: { Authorization: authHeader, Accept: 'application/json' },
      });

      if (isBlockedHttpStatus(res.status)) {
        return { status: 'blocked', httpStatus: res.status, rows: [], skips };
      }
      if (!res.ok) {
        return {
          status: allRows.length > 0 ? 'ok' : 'error',
          httpStatus: res.status,
          rows: deduplicateRows(allRows),
          skips,
          error: `HTTP ${res.status}`,
        };
      }

      const bodyText = await res.text();
      const parsedPage = parseAffiliateFeed({
        format: 'impact',
        content: bodyText,
        source,
        defaultBrand: config.defaultBrand || '',
        declaredCurrency: config.declaredCurrency || null,
        defaultGender: config.defaultGender || null,
        brandFilter,
        maxItems: maxItems - allRows.length,
        skips,
      });

      allRows.push(...parsedPage.rows);

      let json;
      try {
        json = JSON.parse(bodyText);
      } catch {
        break;
      }
      const nextUri = json?.['@nextpageuri'];
      nextUrl = nextUri ? new URL(nextUri, 'https://api.impact.com').toString() : null;
    }
  }

  return {
    status: 'ok',
    httpStatus: 200,
    rows: deduplicateRows(allRows).slice(0, maxItems),
    skips,
  };
}

/**
 * Live paginator for CJ Affiliate Product Search GraphQL API.
 * Reads credentials from `config` or `CJ_API_TOKEN` / `CJ_PUBLISHER_ID`.
 */
export async function fetchCjCatalog(config = {}, options = {}) {
  const apiToken = config.apiToken || process.env.CJ_API_TOKEN;
  const publisherId = config.publisherId || process.env.CJ_PUBLISHER_ID;
  const maxItems = Math.max(1, Number(options.maxItems ?? config.maxItems ?? 500));
  const delayMs = options.delayMs ?? DEFAULT_DELAY_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const source = config.source || options.source || 'affiliate_cj';
  const brandFilter = options.brandFilter ?? config.brandFilter ?? null;

  const skips = {
    non_apparel: 0,
    currency_unknown: 0,
    invalid_price: 0,
    invalid_image: 0,
    invalid_source_url: 0,
    missing_name: 0,
    brand_filtered: 0,
  };

  if (!apiToken || !publisherId) {
    return {
      status: 'skipped_missing_credentials',
      rows: [],
      skips,
      error: 'Missing CJ_API_TOKEN or CJ_PUBLISHER_ID',
    };
  }

  const allRows = [];
  let offset = 0;
  const pageSize = Math.min(100, maxItems);

  while (allRows.length < maxItems) {
    if (offset > 0) await sleep(delayMs);

    const keywordsFilter = config.keywords
      ? `, keywords: ${JSON.stringify(String(config.keywords))}`
      : '';
    const query = `{
      shoppingProducts(companyId: ${JSON.stringify(String(publisherId))}, limit: ${pageSize}, offset: ${offset}${keywordsFilter}) {
        totalCount
        count
        resultList {
          id
          title
          description
          brand
          link
          imageLink
          googleProductCategory
          productType
          price { amount currency }
          salePrice { amount currency }
        }
      }
    }`;

    const res = await politeFetch('https://ads.api.cj.com/query', {
      ...options,
      method: 'POST',
      timeoutMs,
      headers: {
        Authorization: `Bearer ${apiToken}`,
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({ query }),
    });

    if (isBlockedHttpStatus(res.status)) {
      return { status: 'blocked', httpStatus: res.status, rows: [], skips };
    }
    if (!res.ok) {
      return {
        status: allRows.length > 0 ? 'ok' : 'error',
        httpStatus: res.status,
        rows: deduplicateRows(allRows),
        skips,
        error: `HTTP ${res.status}`,
      };
    }

    const bodyText = await res.text();
    const parsedPage = parseAffiliateFeed({
      format: 'cj',
      content: bodyText,
      source,
      defaultBrand: config.defaultBrand || '',
      declaredCurrency: config.declaredCurrency || null,
      defaultGender: config.defaultGender || null,
      brandFilter,
      maxItems: maxItems - allRows.length,
      skips,
    });

    allRows.push(...parsedPage.rows);

    let json;
    try {
      json = JSON.parse(bodyText);
    } catch {
      break;
    }
    const resultCount = json?.data?.shoppingProducts?.resultList?.length ?? 0;
    if (resultCount < pageSize) break;
    offset += resultCount;
  }

  return {
    status: 'ok',
    httpStatus: 200,
    rows: deduplicateRows(allRows).slice(0, maxItems),
    skips,
  };
}
