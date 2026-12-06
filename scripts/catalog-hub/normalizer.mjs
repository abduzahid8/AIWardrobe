import crypto from 'node:crypto';
import catalogImageUrlPkg from '../lib/catalogImageUrl.js';

const { normalizeCatalogImageUrl } = catalogImageUrlPkg;

export const VALID_CATEGORIES = new Set([
  'tops',
  'bottoms',
  'shoes',
  'dresses',
  'outerwear',
  'outfits',
]);

export const VALID_GARMENT_TYPES = new Set([
  'upper_body',
  'lower_body',
  'dresses',
  'shoes',
  'outfit',
]);

export const VALID_GENDERS = new Set(['menswear', 'womenswear', 'unisex']);

const CATEGORY_TO_GARMENT_TYPE = {
  tops: 'upper_body',
  outerwear: 'upper_body',
  bottoms: 'lower_body',
  dresses: 'dresses',
  shoes: 'shoes',
  outfits: 'outfit',
};

const NON_APPAREL_PATTERNS = [
  /\b(?:e[\s-]?)?gift[\s-]?cards?\b/i,
  /\bgift\s*(?:box(?:es)?|wrap(?:ping)?|voucher|certificate)\b/i,
  /\bcandles?\b/i,
  /\bfragrances?\b/i,
  /\bperfumes?\b/i,
  /\bcolognes?\b/i,
  /\beau\s+de\s+(?:parfum|toilette|cologne)\b/i,
  /\bshoe\s+trees?\b/i,
  /\bshoe\s+polish\b/i,
  /\b(?:shoe|sneaker|leather|suede)?\s*cleaners?\b/i,
  /\bwaterproofing\s+sprays?\b/i,
  /\bkey\s*-?\s*chains?\b/i,
  /\bstickers?\b/i,
  /\bmagazines?\b/i,
  /\bbooks?\b/i,
  /\btowels?\b/i,
  /\bblankets?\b/i,
  /\bmugs?\b/i,
  /\bwater\s+bottles?\b/i,
  /\b(?:iphone|smart\s*phone|phone)\s+cases?\b/i,
];

function toTextList(value) {
  if (Array.isArray(value)) return value.map((v) => String(v ?? '')).join(' ');
  return String(value ?? '');
}

function stripHtml(html) {
  if (!html) return '';
  return String(html)
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Checks whether a catalog item is a non-apparel accessory/merchandise item
 * that must be excluded from outfit composition.
 */
export function isNonApparelItem(nameOrItem, description = '', categoryText = '', tags = '') {
  let name = '';
  let cat = categoryText;
  let tagText = tags;

  if (nameOrItem && typeof nameOrItem === 'object') {
    name = String(nameOrItem.name || nameOrItem.title || '');
    cat = toTextList(nameOrItem.category || nameOrItem.product_type || nameOrItem.productType || '');
    tagText = toTextList(nameOrItem.tags || '');
  } else {
    name = String(nameOrItem ?? '');
  }

  const combined = `${name} ${toTextList(cat)} ${toTextList(tagText)}`.trim();
  if (!combined) return false;
  return NON_APPAREL_PATTERNS.some((pattern) => pattern.test(combined));
}

/**
 * Infers canonical `category` and `garment_type` from raw product metadata.
 */
export function inferCategoryAndGarmentType(input, categoryHint = '', tags = '') {
  let rawCategory = '';
  let rawGarmentType = '';
  let name = '';
  let productType = '';
  let tagText = '';

  if (input && typeof input === 'object') {
    rawCategory = String(input.category || '').trim().toLowerCase();
    rawGarmentType = String(input.garment_type || '').trim().toLowerCase();
    name = String(input.name || input.title || '');
    productType = String(input.product_type || input.productType || input.type || '');
    tagText = toTextList(input.tags || input.collections || '');
  } else {
    name = String(input ?? '');
    productType = String(categoryHint ?? '');
    tagText = toTextList(tags);
  }

  if (VALID_CATEGORIES.has(rawCategory)) {
    const garmentType = VALID_GARMENT_TYPES.has(rawGarmentType)
      ? rawGarmentType
      : CATEGORY_TO_GARMENT_TYPE[rawCategory];
    return { category: rawCategory, garment_type: garmentType };
  }

  // Order matters: check name + productType + rawCategory + tags (never noisy descriptions).
  const text = `${productType} ${rawCategory} ${name} ${tagText}`.toLowerCase();

  // Bottoms check for bootcut/jeans before shoe check catches "boot"
  const isBootcutBottom = /\bboot[\s-]?cut\b/.test(text);

  if (
    !isBootcutBottom &&
    /\b(shoes?|boots?|sneakers?|trainers?|loafers?|oxfords(?!\s+(?:shirt|cloth))|oxford\s+(?:shoes?|brogues?)|derbies|derby\s+(?:shoes?|boots?)|brogues?|monk\s*straps?|chelsea\s+boots?|chukkas?|moccasins?|espadrilles?|sandals?|slides?|mules?|clogs?|heels?|pumps?|stilettos?|wedges?|ballet\s+flats?|footwear|slip[\s-]?ons?)\b/.test(
      text
    )
  ) {
    return { category: 'shoes', garment_type: 'shoes' };
  }

  if (
    /\b(dress(?:es)?|gowns?|sundress(?:es)?|jumpsuits?|rompers?|playsuits?|kaftans?|caftans?|abayas?)\b/.test(
      text
    )
  ) {
    return { category: 'dresses', garment_type: 'dresses' };
  }

  if (
    /\b(trousers?|pants?|chinos?|jeans?|shorts?|skirts?|leggings?|joggers?|sweatpants?|track\s*pants?|slacks|culottes|capris?|bermudas?|boardshorts?|swim\s*trunks?)\b/.test(
      text
    ) ||
    (/\bdenim\b/.test(text) && !/\b(jacket|coat|shirt|overshirt|shacket|vest|blazer)\b/.test(text))
  ) {
    return { category: 'bottoms', garment_type: 'lower_body' };
  }

  if (
    /\b(suits?|tuxedos?|co-?ords?|two[\s-]?piece|matching\s+sets?|tracksuits?|outfits?)\b/.test(
      text
    ) &&
    !/\b(suit\s+jacket|suit\s+blazer|suit\s+trouser|suit\s+pant|swimsuit|bodysuit|jumpsuit)\b/.test(
      text
    )
  ) {
    return { category: 'outfits', garment_type: 'outfit' };
  }

  if (
    /\b(outerwear|jackets?|coats?|overcoats?|trench(?:es)?|parkas?|blazers?|sport\s+coats?|suit\s+jackets?|anoraks?|windbreakers?|bombers?|puffers?|gilets?|peacoats?|raincoats?|shearlings?|blousons?|overshirts?|shackets?|capes?|ponchos?|quilted\s+vests?|puffer\s+vests?)\b/.test(
      text
    )
  ) {
    return { category: 'outerwear', garment_type: 'upper_body' };
  }

  if (
    /\b(tops?|t[\s-]?shirts?|tees?|shirts?|polos?|blouses?|tanks?|camisoles?|sweaters?|jumpers?|pullovers?|knitwear|knits?|hoodies?|sweatshirts?|fleeces?|henleys?|turtlenecks?|mock\s*necks?|cardigans?|bodysuits?|tunics?|jerseys?)\b/.test(
      text
    )
  ) {
    return { category: 'tops', garment_type: 'upper_body' };
  }

  if (VALID_GARMENT_TYPES.has(rawGarmentType)) {
    const reverseMap = {
      upper_body: 'tops',
      lower_body: 'bottoms',
      dresses: 'dresses',
      shoes: 'shoes',
      outfit: 'outfits',
    };
    return { category: reverseMap[rawGarmentType], garment_type: rawGarmentType };
  }

  return { category: 'tops', garment_type: 'upper_body' };
}

/**
 * Infers canonical `gender` ('menswear' | 'womenswear' | 'unisex').
 */
export function inferGender(input, defaultGender = null) {
  let explicit = '';
  let haystack = '';
  let categoryHint = '';

  if (input && typeof input === 'object') {
    explicit = String(input.gender || '').trim().toLowerCase();
    categoryHint = String(input.category || '').trim().toLowerCase();
    haystack = [
      input.product_type,
      input.productType,
      input.rawCategory,
      input.category,
      toTextList(input.tags),
      toTextList(input.collections),
      input.name,
      input.title,
      input.source_url,
      input.url,
      input.link,
    ]
      .filter(Boolean)
      .join(' ')
      .toLowerCase();
  } else {
    haystack = String(input ?? '').toLowerCase();
    explicit = haystack.trim();
  }

  const checkGenderString = (s) => {
    if (!s) return null;
    if (/\b(unisex|genderless|all[\s-]?gender)\b/i.test(s)) return 'unisex';
    if (
      /\b(womenswear|women'?s?|woman|female|ladies|femme|donna|damen)\b/i.test(s) ||
      /(?:^|[^\p{L}\p{N}])(women|womens|womenswear|female|женск\p{L}*)(?:$|[^\p{L}\p{N}])/iu.test(s)
    ) {
      return 'womenswear';
    }
    if (
      /\b(menswear|men'?s?|man|male|homme|uomo|herren)\b/i.test(s) ||
      /(?:^|[^\p{L}\p{N}])(men|mens|menswear|male|мужск\p{L}*)(?:$|[^\p{L}\p{N}])/iu.test(s)
    ) {
      return 'menswear';
    }
    return null;
  };

  const fromExplicit = checkGenderString(explicit);
  if (fromExplicit) return fromExplicit;

  const fromHaystack = checkGenderString(haystack);
  if (fromHaystack) return fromHaystack;

  if (categoryHint === 'dresses') return 'womenswear';

  if (defaultGender && VALID_GENDERS.has(String(defaultGender).toLowerCase())) {
    return String(defaultGender).toLowerCase();
  }

  return 'unisex';
}

/**
 * Parses a numeric price from varied storefront/feed string formats.
 * Returns a finite number or null when unparseable.
 */
export function parsePriceNumber(raw) {
  if (typeof raw === 'number') {
    return Number.isFinite(raw) ? raw : null;
  }
  if (raw === null || raw === undefined) return null;

  let str = String(raw).trim();
  if (!str) return null;

  // Keep leading minus if negative so callers can distinguish <= 0 vs NaN
  const isNegative = /^-/.test(str);
  // Strip currency codes/symbols and spaces, keep digits, dots, commas
  str = str.replace(/[^\d.,]/g, '');
  if (!str) return null;

  const hasComma = str.includes(',');
  const hasDot = str.includes('.');

  if (hasComma && hasDot) {
    // Whichever separator appears last is the decimal separator
    if (str.lastIndexOf(',') > str.lastIndexOf('.')) {
      str = str.replace(/\./g, '').replace(',', '.');
    } else {
      str = str.replace(/,/g, '');
    }
  } else if (hasComma) {
    const parts = str.split(',');
    if (parts.length === 2 && parts[1].length <= 2) {
      str = `${parts[0]}.${parts[1]}`;
    } else {
      str = str.replace(/,/g, '');
    }
  } else if (hasDot) {
    const parts = str.split('.');
    if (parts.length > 2) {
      // Multiple dots e.g. 1.299.000 -> thousands separators
      const last = parts[parts.length - 1];
      if (last.length === 3) {
        str = parts.join('');
      } else {
        str = parts.slice(0, -1).join('') + '.' + last;
      }
    }
  }

  const parsed = Number.parseFloat(str);
  if (!Number.isFinite(parsed)) return null;
  return isNegative ? -parsed : parsed;
}

function normalizeCurrency(rawCurrency, declaredCurrency) {
  const mapCode = (val) => {
    if (!val) return '';
    const upper = String(val).trim().toUpperCase();
    if (upper === 'RUR') return 'RUB';
    return upper;
  };

  const rowCur = mapCode(rawCurrency);
  if (/^[A-Z]{3}$/.test(rowCur) && rowCur !== 'XXX') return rowCur;

  const declCur = mapCode(declaredCurrency);
  if (/^[A-Z]{3}$/.test(declCur) && declCur !== 'XXX') return declCur;

  return null;
}

function ensureHttpsUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return null;
  let value = rawUrl.trim();
  if (!value) return null;
  if (value.startsWith('//')) {
    value = `https:${value}`;
  }
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== 'https:') return null;
    return parsed.toString();
  } catch {
    return null;
  }
}

function slugPart(str, maxLen = 40) {
  const s = String(str || '')
    .toLowerCase()
    .replace(/https?:\/\//g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, maxLen)
    .replace(/-+$/, '');
  return s || 'item';
}

function buildStableId(source, externalId, name, imageUrl) {
  const sourceSlug = slugPart(source, 32);
  if (externalId) {
    const extStr = String(externalId).trim();
    const extSlug = slugPart(extStr, 64);
    if (extStr.length <= 64 && /^[a-z0-9\-_]+$/i.test(extStr)) {
      return `${sourceSlug}-${extSlug}`;
    }
    const hash = crypto.createHash('sha256').update(`${source}::${extStr}`).digest('hex').slice(0, 10);
    return `${sourceSlug}-${extSlug}-${hash}`;
  }
  const hash = crypto
    .createHash('sha256')
    .update(`${source}::${name}::${imageUrl}`)
    .digest('hex')
    .slice(0, 12);
  return `${sourceSlug}-${slugPart(name, 48)}-${hash}`;
}

function incSkip(skips, key) {
  if (skips && typeof skips === 'object') {
    skips[key] = (skips[key] || 0) + 1;
  }
}

/**
 * Normalizes a raw product record into an exact `public.shop_catalog` row,
 * enforcing Gate F currency honesty, positive price, HTTPS URLs, image URL
 * repair, and non-apparel filtering. Returns null if the row fails any gate.
 */
export function normalizeCatalogRow(raw, ctx = {}, skips = {}) {
  if (!raw || typeof raw !== 'object') {
    incSkip(skips, 'invalid_row');
    return null;
  }

  const name = stripHtml(raw.name || raw.title || '').slice(0, 240);
  if (!name) {
    incSkip(skips, 'missing_name');
    return null;
  }

  if (
    isNonApparelItem({
      name,
      category: raw.category,
      product_type: raw.product_type || raw.productType,
      tags: raw.tags,
    })
  ) {
    incSkip(skips, 'non_apparel');
    return null;
  }

  // Gate F currency honesty: require valid 3-letter ISO currency from row or ctx.declaredCurrency
  const currency = normalizeCurrency(
    raw.currency || raw.priceCurrency,
    ctx.declaredCurrency
  );
  if (!currency) {
    incSkip(skips, 'currency_unknown');
    return null;
  }

  const price = parsePriceNumber(raw.price);
  if (price === null || !Number.isFinite(price) || price <= 0) {
    incSkip(skips, 'invalid_price');
    return null;
  }

  // Repair and validate HTTPS image URL
  const rawImgInput = raw.image_url || raw.imageUrl || raw.image_link || raw.image || '';
  const protoFixedImg = typeof rawImgInput === 'string' && rawImgInput.trim().startsWith('//')
    ? `https:${rawImgInput.trim()}`
    : rawImgInput;
  const repairedImg = normalizeCatalogImageUrl(protoFixedImg);
  const imageUrl = ensureHttpsUrl(repairedImg);
  if (!imageUrl || /\.(?:jpe?g|png|webp|avif|gif)&/i.test(imageUrl.split('?')[0])) {
    incSkip(skips, 'invalid_image');
    return null;
  }

  const rawSourceUrl = raw.source_url || raw.sourceUrl || raw.url || raw.link || '';
  const sourceUrl = ensureHttpsUrl(rawSourceUrl);
  if (!sourceUrl) {
    incSkip(skips, 'invalid_source_url');
    return null;
  }

  const brand = stripHtml(raw.brand || raw.vendor || ctx.defaultBrand || '').slice(0, 120) || 'Unknown';
  const source = String(raw.source || ctx.source || 'catalog_hub').trim() || 'catalog_hub';
  const externalIdRaw = raw.external_id ?? raw.externalId ?? null;
  const externalId =
    externalIdRaw !== null && externalIdRaw !== undefined && String(externalIdRaw).trim() !== ''
      ? String(externalIdRaw).trim()
      : null;

  const { category, garment_type } = inferCategoryAndGarmentType(raw);
  const gender = inferGender(
    {
      ...raw,
      rawCategory: raw.category,
      category,
      source_url: sourceUrl,
    },
    ctx.defaultGender ?? null
  );

  const description = stripHtml(raw.description || raw.body_html || '').slice(0, 1000);
  const id = raw.id && String(raw.id).trim()
    ? String(raw.id).trim()
    : buildStableId(source, externalId, name, imageUrl);

  const sortOrderNum = Number(raw.sort_order ?? ctx.sortOrder ?? 0);
  const sort_order = Number.isFinite(sortOrderNum) ? Math.trunc(sortOrderNum) : 0;
  const now = ctx.now || new Date().toISOString();

  return {
    id,
    brand,
    name,
    price,
    currency,
    category,
    garment_type,
    gender,
    description,
    image_url: imageUrl,
    source,
    source_url: sourceUrl,
    external_id: externalId,
    is_active: raw.is_active === false ? false : true,
    sort_order,
    last_seen_at: raw.last_seen_at || now,
    updated_at: raw.updated_at || now,
  };
}

export const BOT_USER_AGENT = 'AIWardrobeCatalogBot/1.0 (+https://aiwardrobe.app)';

export function sleep(ms) {
  if (!ms || ms <= 0) return Promise.resolve();
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function isBlockedHttpStatus(status) {
  return status === 403 || status === 429;
}

/**
 * Performs a polite HTTPS fetch with honest bot User-Agent and timeout.
 * Never attempts to bypass 403/429/CAPTCHA responses.
 */
export async function politeFetch(url, options = {}) {
  const fetchImpl = options.fetch || globalThis.fetch;
  if (typeof fetchImpl !== 'function') {
    throw new Error('Global fetch is unavailable in this Node runtime.');
  }
  const timeoutMs = options.timeoutMs ?? 15000;
  const headers = {
    'User-Agent': options.userAgent || BOT_USER_AGENT,
    Accept: options.accept || 'application/json, text/html, application/xml, text/plain;q=0.9, */*;q=0.8',
    ...(options.headers || {}),
  };

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new Error(`Request timeout after ${timeoutMs}ms`)), timeoutMs);
  try {
    return await fetchImpl(url, {
      method: options.method || 'GET',
      headers,
      body: options.body,
      redirect: options.redirect || 'follow',
      signal: options.signal || controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

const BRAND_FILTER_SYNONYMS = {
  'hugo boss': ['hugo boss', 'boss', 'boss business', 'boss bodywear', 'boss black', 'boss orange', 'boss green', 'hugo'],
  hm: ['h m', 'hm'],
  'h m': ['h m', 'hm'],
  hermes: ['hermes'],
  'ralph lauren': ['ralph lauren', 'polo ralph lauren', 'rrl'],
  zegna: ['zegna', 'ermenegildo zegna'],
  'saint laurent': ['saint laurent', 'yves saint laurent', 'ysl'],
  'emporio armani': ['emporio armani', 'ea7'],
  'comme des garcons': ['comme des garcons', 'cdg'],
};

export function normalizeBrandToken(value) {
  return String(value || '')
    .normalize('NFKD')
    .replace(/\p{M}/gu, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()
    .replace(/\s+/g, ' ');
}

export function parseBrandFilterList(brandFilter) {
  if (!brandFilter) return [];
  const rawList = Array.isArray(brandFilter)
    ? brandFilter
    : String(brandFilter).split(',');
  const expanded = [];
  for (const item of rawList) {
    const norm = normalizeBrandToken(item);
    if (!norm) continue;
    expanded.push(norm);
    const syns = BRAND_FILTER_SYNONYMS[norm];
    if (syns) expanded.push(...syns);
  }
  return [...new Set(expanded)];
}

export function matchesBrandFilter(brandName, filterTokens) {
  if (!Array.isArray(filterTokens) || filterTokens.length === 0) return true;
  const norm = normalizeBrandToken(brandName);
  if (!norm) return false;
  return filterTokens.some((token) => norm === token || norm.includes(token));
}

/**
 * Deduplicates normalized catalog rows by `id` and `(source, external_id)`.
 */
export function deduplicateRows(rows) {
  if (!Array.isArray(rows)) return [];
  const seenIds = new Set();
  const seenExternal = new Set();
  const out = [];

  for (const row of rows) {
    if (!row || !row.id) continue;
    if (seenIds.has(row.id)) continue;

    if (row.external_id) {
      const extKey = `${row.source || ''}::${row.external_id}`;
      if (seenExternal.has(extKey)) continue;
      seenExternal.add(extKey);
    }

    seenIds.add(row.id);
    out.push(row);
  }

  return out;
}
