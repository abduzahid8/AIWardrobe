import catalogImageUrlPkg from '../../lib/catalogImageUrl.js';
import {
  BOT_USER_AGENT,
  deduplicateRows,
  isBlockedHttpStatus,
  matchesBrandFilter,
  normalizeCatalogRow,
  parseBrandFilterList,
  parsePriceNumber,
  politeFetch,
  sleep,
} from '../normalizer.mjs';

const { normalizeCatalogImageUrl } = catalogImageUrlPkg;

export const DEFAULT_DELAY_MS = 1200;
const DEFAULT_TIMEOUT_MS = 15000;
const DEFAULT_MAX_ITEMS = 250;
const MAX_RETRY_AFTER_SEC = 5;

function normalizeBaseUrl(rawUrl) {
  const value = String(rawUrl || '').trim();
  if (!value) return '';
  const withProto = /^https?:\/\//i.test(value) ? value : `https://${value}`;
  return withProto.replace(/\/+$/, '');
}

function extractCurrencyFromHtml(html) {
  if (!html || typeof html !== 'string') return null;
  const patterns = [
    /Shopify\.currency\s*=\s*\{[^}]*["']active["']\s*:\s*["']([A-Za-z]{3})["']/i,
    /Shopify\.currency\.active\s*=\s*["']([A-Za-z]{3})["']/i,
    /["']currency["']\s*:\s*\{\s*["']active["']\s*:\s*["']([A-Za-z]{3})["']/i,
    /<meta[^>]+(?:property|name|itemprop)=["'](?:og:price:currency|product:price:currency|priceCurrency)["'][^>]+content=["']([A-Za-z]{3})["']/i,
    /<meta[^>]+content=["']([A-Za-z]{3})["'][^>]+(?:property|name|itemprop)=["'](?:og:price:currency|product:price:currency|priceCurrency)["']/i,
    /["']priceCurrency["']\s*:\s*["']([A-Za-z]{3})["']/i,
  ];
  for (const re of patterns) {
    const m = html.match(re);
    if (m && m[1]) {
      const code = m[1].trim().toUpperCase();
      if (/^[A-Z]{3}$/.test(code) && code !== 'XXX') return code;
    }
  }
  return null;
}

async function detectShopifyCurrencyDetail(baseUrl, options = {}) {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  if (!cleanUrl) return { currency: null, blocked: false, httpStatus: 0 };

  try {
    const res = await politeFetch(cleanUrl, {
      ...options,
      timeoutMs: options.timeoutMs ?? DEFAULT_TIMEOUT_MS,
      accept: 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.8',
    });
    if (isBlockedHttpStatus(res.status)) {
      return { currency: null, blocked: true, httpStatus: res.status };
    }
    if (!res.ok) {
      return { currency: null, blocked: false, httpStatus: res.status };
    }
    const html = await res.text();
    return {
      currency: extractCurrencyFromHtml(html),
      blocked: false,
      httpStatus: res.status,
    };
  } catch {
    return { currency: null, blocked: false, httpStatus: 0 };
  }
}

/**
 * Detects the active 3-letter ISO currency from a Shopify storefront homepage.
 * Gate F honesty: returns null if no currency is explicitly observed.
 */
export async function detectShopifyCurrency(baseUrl, options = {}) {
  const detail = await detectShopifyCurrencyDetail(baseUrl, options);
  return detail.currency;
}

function pickRepresentativeVariant(variants) {
  if (!Array.isArray(variants) || variants.length === 0) return null;
  let fallback = null;
  for (const v of variants) {
    if (!v || typeof v !== 'object') continue;
    const price = parsePriceNumber(v.price);
    if (price !== null && Number.isFinite(price) && price > 0) {
      if (v.available === true) return v;
      if (!fallback) fallback = v;
    }
  }
  return fallback || variants[0];
}

/**
 * Extracts deduplicated valid HTTPS candidate image URLs from a Shopify product object,
 * repaired via `normalizeCatalogImageUrl` (up to `max`, default 6).
 */
export function extractShopifyCandidateImages(product, max = 6) {
  if (!product || typeof product !== 'object') return [];
  const cap = Math.max(1, Number(max || 6));
  const rawCandidates = [];

  if (Array.isArray(product.images)) {
    for (const img of product.images) {
      if (typeof img === 'string') rawCandidates.push(img);
      else if (img && typeof img === 'object') rawCandidates.push(img.src || img.url || '');
    }
  }
  if (product.image) {
    if (typeof product.image === 'string') rawCandidates.push(product.image);
    else if (typeof product.image === 'object') rawCandidates.push(product.image.src || product.image.url || '');
  }
  if (product.image_url) rawCandidates.push(product.image_url);

  const seen = new Set();
  const out = [];
  for (const raw of rawCandidates) {
    if (out.length >= cap) break;
    if (typeof raw !== 'string') continue;
    let val = raw.trim();
    if (!val) continue;
    if (val.startsWith('//')) val = `https:${val}`;
    const repaired = normalizeCatalogImageUrl(val);
    if (!repaired) continue;
    try {
      const parsed = new URL(repaired);
      if (parsed.protocol !== 'https:') continue;
      const clean = parsed.toString();
      if (/\.(?:jpe?g|png|webp|avif|gif)&/i.test(clean.split('?')[0])) continue;
      if (seen.has(clean)) continue;
      seen.add(clean);
      out.push(clean);
    } catch {
      // Skip invalid URLs
    }
  }
  return out;
}

/**
 * Normalizes a single Shopify `/products.json` product object into a `shop_catalog` row.
 */
export function normalizeShopifyProduct(product, brandConfig = {}, collectionMap = null, ctx = {}, skips = {}) {
  if (!product || typeof product !== 'object') return null;

  const baseUrl = normalizeBaseUrl(brandConfig.baseUrl || ctx.baseUrl || '');
  const handle = String(product.handle || '').trim();
  const sourceUrl = handle && baseUrl
    ? `${baseUrl}/products/${handle}`
    : String(product.url || product.source_url || '').trim();

  const variant = pickRepresentativeVariant(product.variants);
  const price = variant ? variant.price : product.price;
  const variantCurrency =
    variant?.presentment_prices?.[0]?.price?.currency_code ||
    product.currency ||
    null;

  const imageUrl =
    product.images?.[0]?.src ||
    product.image?.src ||
    product.image_url ||
    '';

  const baseTags = Array.isArray(product.tags)
    ? product.tags.map(String)
    : typeof product.tags === 'string'
      ? product.tags.split(',').map((t) => t.trim()).filter(Boolean)
      : [];

  if (ctx.collectionHandle) {
    baseTags.push(String(ctx.collectionHandle));
    if (collectionMap instanceof Map) {
      const colTitle = collectionMap.get(String(ctx.collectionHandle));
      if (Array.isArray(colTitle)) baseTags.push(...colTitle);
    }
  }
  if (collectionMap instanceof Map) {
    const byId = collectionMap.get(String(product.id));
    if (Array.isArray(byId)) baseTags.push(...byId);
    if (handle) {
      const byHandle = collectionMap.get(handle);
      if (Array.isArray(byHandle)) baseTags.push(...byHandle);
    }
  }

  const slug = brandConfig.slug || ctx.slug || 'shopify';
  const source = ctx.source || `shopify_${slug}`;

  return normalizeCatalogRow(
    {
      external_id: product.id != null ? String(product.id) : null,
      brand: product.vendor || brandConfig.name || ctx.defaultBrand || 'Unknown',
      name: product.title || product.name || '',
      price,
      currency: variantCurrency,
      product_type: product.product_type || '',
      tags: baseTags,
      description: product.body_html || product.description || '',
      image_url: imageUrl,
      source_url: sourceUrl,
      source,
      sort_order: ctx.sortOrder ?? 0,
    },
    {
      declaredCurrency: ctx.declaredCurrency || brandConfig.currency || null,
      source,
      defaultBrand: brandConfig.name || ctx.defaultBrand,
      defaultGender: ctx.defaultGender ?? brandConfig.defaultGender ?? null,
      now: ctx.now,
      sortOrder: ctx.sortOrder ?? 0,
    },
    skips
  );
}

function parsePoliteRetryAfterMs(res) {
  if (!res || res.status !== 429) return null;
  const raw = res.headers?.get?.('retry-after');
  if (!raw) return null;
  const trimmed = String(raw).trim();
  if (!/^\d+(?:\.\d+)?$/.test(trimmed)) return null;
  const sec = Number.parseFloat(trimmed);
  if (!Number.isFinite(sec) || sec < 0 || sec > MAX_RETRY_AFTER_SEC) return null;
  return Math.round(sec * 1000);
}

async function fetchWithPolite429Retry(url, fetchOptions, delayMs) {
  let res = await politeFetch(url, fetchOptions);
  if (res.status === 429) {
    const retryMs = parsePoliteRetryAfterMs(res);
    if (retryMs !== null) {
      await sleep(Math.max(delayMs, retryMs));
      res = await politeFetch(url, fetchOptions);
    }
  }
  return res;
}

function normalizeCollectionHandles(brandConfig, options) {
  const raw =
    options.collectionHandles ??
    options.collectionHandle ??
    brandConfig?.collectionHandles ??
    brandConfig?.collectionHandle ??
    null;
  if (!raw) return [];
  const list = Array.isArray(raw) ? raw : String(raw).split(',');
  return [...new Set(list.map((s) => String(s || '').trim()).filter(Boolean))];
}

/**
 * Fetches and normalizes products from a public Shopify storefront (`/collections.json` + `/products.json`,
 * or `/collections/<handle>/products.json` when `collectionHandle`/`collectionHandles` is provided).
 * Stops immediately on HTTP 403/429 without bypassing (allows at most one polite Retry-After <= 5s backoff on 429).
 */
export async function fetchShopifyBrand(brandConfig, options = {}) {
  const baseUrl = normalizeBaseUrl(brandConfig?.baseUrl);
  const delayMs = options.delayMs ?? DEFAULT_DELAY_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const maxItems = Math.max(1, Number(options.maxItems ?? brandConfig?.maxItems ?? DEFAULT_MAX_ITEMS));
  const now = options.now || new Date().toISOString();
  const collectionHandles = normalizeCollectionHandles(brandConfig, options);
  const filterTokens = parseBrandFilterList(options.brandFilter ?? brandConfig?.brandFilter);

  const skips = {
    non_apparel: 0,
    currency_unknown: 0,
    invalid_price: 0,
    invalid_image: 0,
    invalid_source_url: 0,
    missing_name: 0,
    brand_filtered: 0,
  };

  if (!baseUrl) {
    return { status: 'error', httpStatus: 0, currency: null, rows: [], skips, error: 'Missing baseUrl' };
  }

  // 1. Resolve currency (Gate F: never invent currency)
  let declaredCurrency =
    brandConfig?.currency && /^[A-Z]{3}$/i.test(String(brandConfig.currency).trim())
      ? String(brandConfig.currency).trim().toUpperCase()
      : null;

  if (!declaredCurrency) {
    const currencyProbe = await detectShopifyCurrencyDetail(baseUrl, { ...options, timeoutMs });
    if (currencyProbe.blocked) {
      return {
        status: 'blocked',
        httpStatus: currencyProbe.httpStatus,
        currency: null,
        rows: [],
        skips,
      };
    }
    declaredCurrency = currencyProbe.currency;
    await sleep(delayMs);
  }

  // 2. Best-effort fetch /collections.json?limit=100 when fetching full storefront
  const collectionMap = new Map();
  let collectionsCount = 0;
  if (collectionHandles.length === 0) {
    try {
      const colRes = await fetchWithPolite429Retry(
        `${baseUrl}/collections.json?limit=100`,
        {
          ...options,
          timeoutMs,
          userAgent: options.userAgent || BOT_USER_AGENT,
        },
        delayMs
      );
      if (isBlockedHttpStatus(colRes.status)) {
        return {
          status: 'blocked',
          httpStatus: colRes.status,
          currency: declaredCurrency,
          rows: [],
          skips,
        };
      }
      if (colRes.ok) {
        const colData = await colRes.json();
        const cols = Array.isArray(colData?.collections) ? colData.collections : [];
        collectionsCount = cols.length;
        for (const c of cols) {
          if (c?.handle && c?.title) {
            collectionMap.set(String(c.handle), [String(c.title)]);
          }
        }
      }
    } catch {
      // Best-effort only
    }
  }

  // 3. Paginate either /collections/<handle>/products.json or /products.json (constant pageLimit avoids offset drift)
  const rawRows = [];
  const pageLimit = Math.min(250, Math.max(1, maxItems));
  const maxPages = Math.max(1, Math.ceil(maxItems / pageLimit) + 2);
  let lastHttpStatus = 200;
  const targets = collectionHandles.length > 0 ? collectionHandles : [null];

  for (const colHandle of targets) {
    if (rawRows.length >= maxItems) break;
    const endpointPrefix = colHandle
      ? `${baseUrl}/collections/${encodeURIComponent(colHandle)}/products.json`
      : `${baseUrl}/products.json`;

    for (let page = 1; page <= maxPages && rawRows.length < maxItems; page++) {
      await sleep(delayMs);
      const url = `${endpointPrefix}?limit=${pageLimit}&page=${page}`;

      let res;
      try {
        res = await fetchWithPolite429Retry(url, { ...options, timeoutMs }, delayMs);
      } catch (err) {
        return {
          status: rawRows.length > 0 ? 'ok' : 'error',
          httpStatus: lastHttpStatus,
          currency: declaredCurrency,
          rows: deduplicateRows(rawRows),
          skips,
          collectionsCount,
          error: err?.message || String(err),
        };
      }

      lastHttpStatus = res.status;
      if (isBlockedHttpStatus(res.status)) {
        return {
          status: 'blocked',
          httpStatus: res.status,
          currency: declaredCurrency,
          rows: [],
          skips,
        };
      }

      if (!res.ok) {
        if (colHandle && targets.length > 1 && res.status === 404) {
          break; // Try next requested collection handle if this one does not exist
        }
        return {
          status: rawRows.length > 0 ? 'ok' : 'error',
          httpStatus: res.status,
          currency: declaredCurrency,
          rows: deduplicateRows(rawRows),
          skips,
          collectionsCount,
          error: `HTTP ${res.status} on ${url}`,
        };
      }

      let payload;
      try {
        payload = await res.json();
      } catch {
        return {
          status: rawRows.length > 0 ? 'ok' : 'error',
          httpStatus: res.status,
          currency: declaredCurrency,
          rows: deduplicateRows(rawRows),
          skips,
          collectionsCount,
          error: `Invalid JSON from ${endpointPrefix}`,
        };
      }

      const products = Array.isArray(payload?.products) ? payload.products : [];
      if (products.length === 0) break;

      for (const product of products) {
        if (rawRows.length >= maxItems) break;
        if (filterTokens.length > 0 && !matchesBrandFilter(product?.vendor || brandConfig?.name || '', filterTokens)) {
          skips.brand_filtered += 1;
          continue;
        }
        const row = normalizeShopifyProduct(
          product,
          brandConfig,
          collectionMap,
          {
            declaredCurrency,
            source: options.source || `shopify_${brandConfig.slug || 'brand'}`,
            defaultBrand: brandConfig.name,
            defaultGender: brandConfig.defaultGender ?? null,
            collectionHandle: colHandle,
            now,
            sortOrder: rawRows.length * 10,
          },
          skips
        );
        if (row) rawRows.push(row);
      }

      if (products.length < pageLimit) break;
    }
  }

  return {
    status: 'ok',
    httpStatus: lastHttpStatus,
    currency: declaredCurrency,
    rows: deduplicateRows(rawRows).slice(0, maxItems),
    skips,
    collectionsCount,
    collectionHandles,
  };
}
