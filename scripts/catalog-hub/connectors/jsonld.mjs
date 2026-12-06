import { XMLParser } from 'fast-xml-parser';
import {
  BOT_USER_AGENT,
  deduplicateRows,
  isBlockedHttpStatus,
  normalizeCatalogRow,
  parsePriceNumber,
  politeFetch,
  sleep,
} from '../normalizer.mjs';

const DEFAULT_DELAY_MS = 350;
const DEFAULT_TIMEOUT_MS = 15000;
const DEFAULT_MAX_ITEMS = 100;

function normalizeBaseUrl(rawUrl) {
  const value = String(rawUrl || '').trim();
  if (!value) return '';
  const withProto = /^https?:\/\//i.test(value) ? value : `https://${value}`;
  return withProto.replace(/\/+$/, '');
}

function resolveUrl(candidate, baseUrl) {
  if (!candidate || typeof candidate !== 'string') return '';
  const trimmed = candidate.trim();
  if (!trimmed) return '';
  if (trimmed.startsWith('//')) return `https:${trimmed}`;
  try {
    return new URL(trimmed, baseUrl).toString();
  } catch {
    return '';
  }
}

function compileRobotsPattern(pattern) {
  let raw = pattern.trim();
  const anchoredEnd = raw.endsWith('$');
  if (anchoredEnd) raw = raw.slice(0, -1);
  const escaped = raw
    .replace(/[.+?^${}()|[\]\\]/g, '\\$&')
    .replace(/\*/g, '.*');
  return new RegExp(`^${escaped}${anchoredEnd ? '$' : ''}`);
}

/**
 * Evaluates whether `targetPath` (path or URL) is allowed under RFC 9309 robots.txt rules
 * for `userAgent`. Most specific User-agent group wins; longest rule match wins (Allow on tie).
 */
export function isUrlAllowedByRobots(robotsTxt, targetPath, userAgent = BOT_USER_AGENT) {
  if (!robotsTxt || typeof robotsTxt !== 'string' || !robotsTxt.trim()) {
    return true;
  }

  let pathToCheck = String(targetPath || '/').trim() || '/';
  if (/^https?:\/\//i.test(pathToCheck)) {
    try {
      const u = new URL(pathToCheck);
      pathToCheck = `${u.pathname}${u.search}`;
    } catch {
      pathToCheck = '/';
    }
  } else if (!pathToCheck.startsWith('/')) {
    pathToCheck = `/${pathToCheck}`;
  }

  const uaLower = String(userAgent || BOT_USER_AGENT).toLowerCase();
  const uaProduct = uaLower.split(/[\s/]/)[0];

  const groups = [];
  let currentGroup = null;
  let seenDirectiveInGroup = false;

  for (const rawLine of robotsTxt.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, '').trim();
    if (!line) continue;

    const colonIdx = line.indexOf(':');
    if (colonIdx === -1) continue;

    const field = line.slice(0, colonIdx).trim().toLowerCase();
    const value = line.slice(colonIdx + 1).trim();

    if (field === 'user-agent') {
      if (!currentGroup || seenDirectiveInGroup) {
        currentGroup = { agents: [], rules: [] };
        groups.push(currentGroup);
        seenDirectiveInGroup = false;
      }
      currentGroup.agents.push(value.toLowerCase());
    } else if ((field === 'disallow' || field === 'allow') && currentGroup) {
      seenDirectiveInGroup = true;
      if (field === 'disallow' && value === '') continue; // Empty Disallow = allow all
      if (!value) continue;
      currentGroup.rules.push({
        type: field,
        pattern: value,
        length: value.length,
        regex: compileRobotsPattern(value),
      });
    }
  }

  const specificRules = [];
  const wildcardRules = [];

  for (const group of groups) {
    const matchesSpecific = group.agents.some(
      (agent) => agent !== '*' && (uaLower.includes(agent) || uaProduct.includes(agent))
    );
    if (matchesSpecific) {
      specificRules.push(...group.rules);
    } else if (group.agents.includes('*')) {
      wildcardRules.push(...group.rules);
    }
  }

  const activeRules = specificRules.length > 0 ? specificRules : wildcardRules;
  if (activeRules.length === 0) return true;

  let bestMatch = null;
  for (const rule of activeRules) {
    if (rule.regex.test(pathToCheck)) {
      if (
        !bestMatch ||
        rule.length > bestMatch.length ||
        (rule.length === bestMatch.length && rule.type === 'allow')
      ) {
        bestMatch = rule;
      }
    }
  }

  return bestMatch ? bestMatch.type === 'allow' : true;
}

function hasType(node, targetTypes) {
  const t = node?.['@type'];
  if (!t) return false;
  const list = Array.isArray(t) ? t : [t];
  return list.some((entry) => {
    const short = String(entry).split('/').pop();
    return targetTypes.has(short);
  });
}

function extractImageUrl(imageField, pageUrl) {
  if (!imageField) return '';
  if (typeof imageField === 'string') return resolveUrl(imageField, pageUrl);
  if (Array.isArray(imageField)) {
    for (const entry of imageField) {
      const resolved = extractImageUrl(entry, pageUrl);
      if (resolved) return resolved;
    }
    return '';
  }
  if (typeof imageField === 'object') {
    return resolveUrl(imageField.url || imageField.contentUrl || imageField['@id'] || '', pageUrl);
  }
  return '';
}

function flattenOffers(offersField) {
  if (!offersField) return [];
  const list = Array.isArray(offersField) ? offersField : [offersField];
  const out = [];
  for (const offer of list) {
    if (!offer || typeof offer !== 'object') continue;
    if (Array.isArray(offer.offers)) {
      out.push(...flattenOffers(offer.offers));
    } else if (offer.offers && typeof offer.offers === 'object') {
      out.push(...flattenOffers(offer.offers));
    }
    out.push(offer);
  }
  return out;
}

function pickBestOffer(offersField) {
  const offers = flattenOffers(offersField);
  let fallback = null;
  for (const offer of offers) {
    const rawPrice =
      offer.price ??
      offer.lowPrice ??
      offer.priceSpecification?.price ??
      offer.priceSpecification?.minPrice;
    const num = parsePriceNumber(rawPrice);
    if (num !== null && Number.isFinite(num) && num > 0) {
      const availability = String(offer.availability || '');
      if (/InStock/i.test(availability)) return { offer, price: num };
      if (!fallback) fallback = { offer, price: num };
    }
  }
  if (fallback) return fallback;
  const first = offers[0];
  return first ? { offer: first, price: first.price ?? first.lowPrice ?? null } : { offer: null, price: null };
}

function extractProductRecord(node, pageUrl, parentGroup = null) {
  const { offer, price } = pickBestOffer(node.offers || parentGroup?.offers);
  const currency =
    offer?.priceCurrency ||
    offer?.priceSpecification?.priceCurrency ||
    node.priceCurrency ||
    null;

  const brandVal = node.brand || parentGroup?.brand || node.manufacturer;
  const brand =
    typeof brandVal === 'string'
      ? brandVal
      : brandVal && typeof brandVal === 'object'
        ? brandVal.name || ''
        : '';

  const imageUrl =
    extractImageUrl(node.image, pageUrl) ||
    extractImageUrl(parentGroup?.image, pageUrl);

  const sourceUrl =
    resolveUrl(node.url || offer?.url || parentGroup?.url || '', pageUrl) ||
    pageUrl;

  const externalId =
    node.sku ||
    node.productID ||
    node.mpn ||
    node.gtin13 ||
    node.gtin ||
    node['@id'] ||
    null;

  const audience = node.audience || parentGroup?.audience;
  const gender =
    node.gender ||
    audience?.suggestedGender ||
    audience?.gender ||
    parentGroup?.gender ||
    '';

  return {
    external_id: externalId ? String(externalId) : null,
    name: node.name || parentGroup?.name || '',
    brand,
    description: node.description || parentGroup?.description || '',
    category: node.category || parentGroup?.category || '',
    gender,
    price,
    currency,
    image_url: imageUrl,
    source_url: sourceUrl,
  };
}

/**
 * Extracts raw Product / ProductGroup JSON-LD records from an HTML document.
 */
export function extractJsonLdProducts(html, pageUrl = 'https://example.com') {
  if (!html || typeof html !== 'string') return [];

  const scriptRegex = /<script\b[^>]*type=["']application\/ld\+json["'][^>]*>([\s\S]*?)<\/script>/gi;
  const results = [];
  const productTypes = new Set(['Product']);
  const groupTypes = new Set(['ProductGroup']);

  const visit = (node, parentGroup = null) => {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
      for (const el of node) visit(el, parentGroup);
      return;
    }

    if (Array.isArray(node['@graph'])) {
      visit(node['@graph'], parentGroup);
    }

    if (hasType(node, groupTypes)) {
      const variants = Array.isArray(node.hasVariant)
        ? node.hasVariant
        : node.hasVariant
          ? [node.hasVariant]
          : [];
      if (variants.length > 0) {
        for (const variant of variants) {
          visit(variant, node);
        }
        return;
      }
      if (node.offers || node.name) {
        results.push(extractProductRecord(node, pageUrl, parentGroup));
        return;
      }
    }

    if (hasType(node, productTypes)) {
      results.push(extractProductRecord(node, pageUrl, parentGroup));
      return;
    }

    if (node.mainEntity) visit(node.mainEntity, parentGroup);
    if (Array.isArray(node.itemListElement)) {
      for (const item of node.itemListElement) {
        visit(item?.item || item, parentGroup);
      }
    }
  };

  let match;
  while ((match = scriptRegex.exec(html)) !== null) {
    const rawJson = match[1].trim();
    if (!rawJson) continue;
    try {
      const parsed = JSON.parse(rawJson);
      visit(parsed);
    } catch {
      // Ignore malformed JSON-LD blocks
    }
  }

  return results;
}

function extractSitemapsFromRobots(robotsTxt, baseUrl) {
  const sitemaps = [];
  if (robotsTxt && typeof robotsTxt === 'string') {
    for (const line of robotsTxt.split(/\r?\n/)) {
      const m = line.match(/^\s*Sitemap\s*:\s*(\S+)/i);
      if (m && m[1]) {
        const resolved = resolveUrl(m[1], baseUrl);
        if (resolved) sitemaps.push(resolved);
      }
    }
  }
  if (sitemaps.length === 0) {
    sitemaps.push(`${baseUrl}/sitemap.xml`);
  }
  return [...new Set(sitemaps)];
}

function collectLocs(entries) {
  if (!entries) return [];
  const arr = Array.isArray(entries) ? entries : [entries];
  return arr
    .map((e) => (typeof e === 'string' ? e : e?.loc))
    .filter((loc) => typeof loc === 'string' && loc.trim().length > 0)
    .map((loc) => loc.trim());
}

/**
 * Fetches and normalizes products from a storefront using /robots.txt, XML sitemaps,
 * and Schema.org JSON-LD Product extraction. Stops immediately on HTTP 403/429.
 */
export async function fetchJsonLdBrand(brandConfig, options = {}) {
  const baseUrl = normalizeBaseUrl(brandConfig?.baseUrl);
  const delayMs = options.delayMs ?? DEFAULT_DELAY_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const maxItems = Math.max(1, Number(options.maxItems ?? brandConfig?.maxItems ?? DEFAULT_MAX_ITEMS));
  const maxPages = Math.max(1, Number(options.maxPages ?? Math.min(maxItems * 2, 120)));
  const userAgent = options.userAgent || BOT_USER_AGENT;
  const now = options.now || new Date().toISOString();

  const skips = {
    non_apparel: 0,
    currency_unknown: 0,
    invalid_price: 0,
    invalid_image: 0,
    invalid_source_url: 0,
    missing_name: 0,
    robots_disallowed: 0,
  };

  if (!baseUrl) {
    return { status: 'error', httpStatus: 0, rows: [], skips, error: 'Missing baseUrl' };
  }

  // 1. Fetch /robots.txt first
  let robotsTxt = '';
  try {
    const robotsRes = await politeFetch(`${baseUrl}/robots.txt`, {
      ...options,
      timeoutMs,
      userAgent,
      accept: 'text/plain,*/*;q=0.8',
    });
    if (isBlockedHttpStatus(robotsRes.status)) {
      return { status: 'blocked', httpStatus: robotsRes.status, rows: [], skips };
    }
    if (robotsRes.ok) {
      robotsTxt = await robotsRes.text();
    }
  } catch {
    // Proceed only if robots.txt unreachable; treat empty robots as allowed
  }

  // 2. Discover candidate product URLs from sitemaps
  const sitemapQueue = brandConfig.sitemapUrl
    ? [resolveUrl(brandConfig.sitemapUrl, baseUrl)]
    : extractSitemapsFromRobots(robotsTxt, baseUrl);

  const xmlParser = new XMLParser({
    ignoreAttributes: false,
    removeNSPrefix: true,
  });

  const visitedSitemaps = new Set();
  const candidateUrls = [];
  const maxSitemaps = 6;

  while (sitemapQueue.length > 0 && visitedSitemaps.size < maxSitemaps && candidateUrls.length < maxPages) {
    const sitemapUrl = sitemapQueue.shift();
    if (!sitemapUrl || visitedSitemaps.has(sitemapUrl)) continue;
    if (!isUrlAllowedByRobots(robotsTxt, sitemapUrl, userAgent)) {
      skips.robots_disallowed += 1;
      continue;
    }
    visitedSitemaps.add(sitemapUrl);

    await sleep(delayMs);
    let smRes;
    try {
      smRes = await politeFetch(sitemapUrl, {
        ...options,
        timeoutMs,
        userAgent,
        accept: 'application/xml,text/xml,*/*;q=0.8',
      });
    } catch {
      continue;
    }

    if (isBlockedHttpStatus(smRes.status)) {
      return { status: 'blocked', httpStatus: smRes.status, rows: [], skips };
    }
    if (!smRes.ok) continue;

    let parsed;
    try {
      const xmlText = await smRes.text();
      parsed = xmlParser.parse(xmlText);
    } catch {
      continue;
    }

    if (parsed?.sitemapindex?.sitemap) {
      const childLocs = collectLocs(parsed.sitemapindex.sitemap);
      const prioritized = [
        ...childLocs.filter((u) => /product|item|shop|catalog/i.test(u)),
        ...childLocs.filter((u) => !/product|item|shop|catalog/i.test(u)),
      ];
      for (const child of prioritized) {
        if (!visitedSitemaps.has(child)) sitemapQueue.push(child);
      }
    }

    if (parsed?.urlset?.url) {
      const locs = collectLocs(parsed.urlset.url);
      const productLike = locs.filter((u) => /\/(product|products|p|item|shop)\b/i.test(u));
      const pool = productLike.length > 0 ? productLike : locs;
      for (const u of pool) {
        if (candidateUrls.length >= maxPages) break;
        if (!isUrlAllowedByRobots(robotsTxt, u, userAgent)) {
          skips.robots_disallowed += 1;
          continue;
        }
        candidateUrls.push(u);
      }
    }
  }

  // 3. Fetch candidate product pages & extract JSON-LD
  const rows = [];
  const source = options.source || `jsonld_${brandConfig.slug || 'brand'}`;
  const declaredCurrency =
    brandConfig?.currency && /^[A-Z]{3}$/i.test(String(brandConfig.currency).trim())
      ? String(brandConfig.currency).trim().toUpperCase()
      : null;

  for (const pageUrl of candidateUrls) {
    if (rows.length >= maxItems) break;
    if (!isUrlAllowedByRobots(robotsTxt, pageUrl, userAgent)) {
      skips.robots_disallowed += 1;
      continue;
    }

    await sleep(delayMs);
    let pageRes;
    try {
      pageRes = await politeFetch(pageUrl, {
        ...options,
        timeoutMs,
        userAgent,
        accept: 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.8',
      });
    } catch {
      continue;
    }

    if (isBlockedHttpStatus(pageRes.status)) {
      return { status: 'blocked', httpStatus: pageRes.status, rows: [], skips };
    }
    if (!pageRes.ok) continue;

    const html = await pageRes.text();
    const extracted = extractJsonLdProducts(html, pageUrl);
    for (const item of extracted) {
      if (rows.length >= maxItems) break;
      const row = normalizeCatalogRow(
        {
          ...item,
          source,
          sort_order: rows.length * 10,
        },
        {
          declaredCurrency,
          source,
          defaultBrand: brandConfig.name,
          defaultGender: brandConfig.defaultGender ?? null,
          now,
          sortOrder: rows.length * 10,
        },
        skips
      );
      if (row) rows.push(row);
    }
  }

  return {
    status: 'ok',
    httpStatus: 200,
    rows: deduplicateRows(rows).slice(0, maxItems),
    skips,
    scannedPages: candidateUrls.length,
  };
}
