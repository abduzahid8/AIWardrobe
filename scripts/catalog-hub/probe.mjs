import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  BOT_USER_AGENT,
  isBlockedHttpStatus,
  politeFetch,
  sleep,
} from './normalizer.mjs';
import { detectShopifyCurrency } from './connectors/shopify.mjs';
import { extractJsonLdProducts, isUrlAllowedByRobots } from './connectors/jsonld.mjs';

const DEFAULT_DELAY_MS = 350;
const DEFAULT_TIMEOUT_MS = 15000;

function normalizeTargetUrl(domainOrUrl) {
  const raw = String(domainOrUrl || '').trim();
  if (!raw) return '';
  const withProto = /^https?:\/\//i.test(raw) ? raw : `https://${raw}`;
  return withProto.replace(/\/+$/, '');
}

function extractSitemaps(robotsTxt) {
  if (!robotsTxt || typeof robotsTxt !== 'string') return [];
  const out = [];
  for (const line of robotsTxt.split(/\r?\n/)) {
    const m = line.match(/^\s*Sitemap\s*:\s*(\S+)/i);
    if (m && m[1]) out.push(m[1].trim());
  }
  return [...new Set(out)];
}

/**
 * Probes a single fashion brand domain politely to detect whether it exposes
 * public Shopify JSON, Schema.org JSON-LD + sitemaps, or blocks direct bots (403/429).
 * Never bypasses WAFs/CAPTCHAs and preserves Gate F currency honesty.
 */
export async function probeDomain(domainOrUrl, options = {}) {
  const baseUrl = normalizeTargetUrl(domainOrUrl);
  const delayMs = options.delayMs ?? DEFAULT_DELAY_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const timestamp = new Date().toISOString();

  if (!baseUrl) {
    return {
      timestamp,
      host: '',
      baseUrl: '',
      httpStatus: 0,
      detectedChannel: 'unknown',
      detectedCurrency: null,
      sampleProductCount: 0,
      sampleCollectionCount: 0,
      robotsStatus: 0,
      robotsAllowed: false,
      sitemaps: [],
      blockNotes: 'Empty domain',
    };
  }

  let host = baseUrl;
  try {
    host = new URL(baseUrl).host;
  } catch {
    // keep raw string
  }

  const blockNotes = [];
  let robotsTxt = '';
  let robotsStatus = 0;
  let sitemaps = [];

  // 1. Probe /robots.txt
  try {
    const robotsRes = await politeFetch(`${baseUrl}/robots.txt`, {
      ...options,
      timeoutMs,
      accept: 'text/plain,*/*;q=0.8',
    });
    robotsStatus = robotsRes.status;
    if (isBlockedHttpStatus(robotsRes.status)) {
      blockNotes.push(`HTTP ${robotsRes.status} on /robots.txt`);
    } else if (robotsRes.ok) {
      robotsTxt = await robotsRes.text();
      sitemaps = extractSitemaps(robotsTxt);
    }
  } catch (err) {
    blockNotes.push(`robots.txt error: ${err?.message || String(err)}`);
  }

  const robotsAllowedProductsJson = isUrlAllowedByRobots(robotsTxt, '/products.json', BOT_USER_AGENT);
  const robotsAllowedHome = isUrlAllowedByRobots(robotsTxt, '/', BOT_USER_AGENT);

  // 2. Probe Shopify /products.json?limit=5 (only if not blocked at robots and allowed)
  let httpStatus = robotsStatus;
  let detectedChannel = 'unknown';
  let sampleProductCount = 0;
  let sampleCollectionCount = 0;
  let detectedCurrency = null;

  await sleep(delayMs);

  if (!isBlockedHttpStatus(robotsStatus) && robotsAllowedProductsJson) {
    try {
      const prodRes = await politeFetch(`${baseUrl}/products.json?limit=5`, {
        ...options,
        timeoutMs,
        accept: 'application/json,*/*;q=0.8',
      });
      httpStatus = prodRes.status;
      if (isBlockedHttpStatus(prodRes.status)) {
        detectedChannel = 'blocked_direct_use_affiliate';
        blockNotes.push(`HTTP ${prodRes.status} on /products.json`);
      } else if (prodRes.ok) {
        const text = await prodRes.text();
        try {
          const json = JSON.parse(text);
          if (Array.isArray(json?.products)) {
            detectedChannel = 'shopify_json';
            sampleProductCount = json.products.length;
          }
        } catch {
          // Not JSON
        }
      }
    } catch (err) {
      blockNotes.push(`/products.json error: ${err?.message || String(err)}`);
    }
  }

  if (detectedChannel === 'shopify_json') {
    await sleep(delayMs);
    try {
      const colRes = await politeFetch(`${baseUrl}/collections.json?limit=10`, {
        ...options,
        timeoutMs,
        accept: 'application/json,*/*;q=0.8',
      });
      if (colRes.ok) {
        const colJson = await colRes.json();
        if (Array.isArray(colJson?.collections)) {
          sampleCollectionCount = colJson.collections.length;
        }
      }
    } catch {
      // Best-effort collection count
    }
  }

  // 3. Probe homepage for currency (Gate F) and JSON-LD fallback
  if (detectedChannel !== 'blocked_direct_use_affiliate' && robotsAllowedHome) {
    await sleep(delayMs);
    try {
      const homeRes = await politeFetch(baseUrl, {
        ...options,
        timeoutMs,
        accept: 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.8',
      });
      if (detectedChannel === 'unknown') httpStatus = homeRes.status;

      if (isBlockedHttpStatus(homeRes.status)) {
        if (detectedChannel === 'unknown') {
          detectedChannel = 'blocked_direct_use_affiliate';
        }
        blockNotes.push(`HTTP ${homeRes.status} on homepage`);
      } else if (homeRes.ok) {
        const html = await homeRes.text();
        // Use detectShopifyCurrency helper if needed or inspect HTML directly
        const curFromShopify = await detectShopifyCurrency(baseUrl, {
          timeoutMs,
          fetch: async () => new Response(html, { status: 200 }),
        });
        if (curFromShopify) {
          detectedCurrency = curFromShopify;
        }
        const jsonLdItems = extractJsonLdProducts(html, baseUrl);
        if (!detectedCurrency && jsonLdItems.length > 0 && jsonLdItems[0].currency) {
          const code = String(jsonLdItems[0].currency).trim().toUpperCase();
          if (/^[A-Z]{3}$/.test(code)) detectedCurrency = code;
        }
        if (detectedChannel === 'unknown' && (jsonLdItems.length > 0 || sitemaps.length > 0)) {
          detectedChannel = 'jsonld_sitemap';
        }
      }
    } catch (err) {
      blockNotes.push(`homepage error: ${err?.message || String(err)}`);
    }
  }

  return {
    timestamp,
    host,
    baseUrl,
    httpStatus,
    detectedChannel,
    detectedCurrency,
    sampleProductCount,
    sampleCollectionCount,
    robotsStatus,
    robotsAllowed: robotsAllowedHome,
    sitemaps,
    blockNotes: blockNotes.join('; ') || null,
  };
}

function parseArgs(argv) {
  const domains = [];
  let registry = 'data/catalog_hub/brands.registry.json';
  let out = '';
  let limit = Infinity;
  let delayMs = DEFAULT_DELAY_MS;

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--domain' && argv[i + 1]) {
      domains.push(...argv[++i].split(',').map((s) => s.trim()).filter(Boolean));
    } else if (token === '--registry' && argv[i + 1]) {
      registry = argv[++i];
    } else if (token === '--out' && argv[i + 1]) {
      out = argv[++i];
    } else if (token === '--limit' && argv[i + 1]) {
      limit = Math.max(1, Number.parseInt(argv[++i], 10) || 1);
    } else if (token === '--delay-ms' && argv[i + 1]) {
      delayMs = Math.max(0, Number.parseInt(argv[++i], 10) || 0);
    }
  }
  return { domains, registry, out, limit, delayMs };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  let targets = args.domains;

  if (targets.length === 0) {
    const absReg = path.resolve(process.cwd(), args.registry);
    if (!fs.existsSync(absReg)) {
      console.error(`Registry not found: ${absReg}. Pass --domain <example.com> or --registry <path>.`);
      process.exit(1);
    }
    const reg = JSON.parse(fs.readFileSync(absReg, 'utf8'));
    targets = (reg.brands || [])
      .map((b) => b.baseUrl)
      .filter(Boolean)
      .slice(0, args.limit);
  }

  const results = [];
  for (const target of targets) {
    const res = await probeDomain(target, { delayMs: args.delayMs });
    results.push(res);
    console.log(
      `${res.host.padEnd(28)} status=${String(res.httpStatus).padEnd(4)} channel=${res.detectedChannel.padEnd(28)} currency=${res.detectedCurrency || 'null'} products=${res.sampleProductCount}`
    );
  }

  if (args.out) {
    const outPath = path.resolve(process.cwd(), args.out);
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, `${JSON.stringify({ generatedAt: new Date().toISOString(), results }, null, 2)}\n`);
    console.log(`Wrote probe report to ${outPath}`);
  } else if (args.domains.length > 0) {
    console.log(JSON.stringify(results, null, 2));
  }
}

const isMain = (() => {
  try {
    return Boolean(process.argv[1]) && import.meta.url === pathToFileURL(fs.realpathSync(process.argv[1])).href;
  } catch {
    return false;
  }
})();

if (isMain) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
