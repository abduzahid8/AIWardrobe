import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { parse as parseCsvSync } from 'csv-parse/sync';
import {
  deduplicateRows,
  matchesBrandFilter,
  normalizeCatalogRow,
  parseBrandFilterList,
} from '../normalizer.mjs';
import { parseAffiliateFeed } from './affiliate.mjs';

function readTextOrGunzip(filePath, rawContent) {
  let buf;
  if (rawContent !== undefined && rawContent !== null) {
    buf = Buffer.isBuffer(rawContent)
      ? rawContent
      : rawContent instanceof Uint8Array
        ? Buffer.from(rawContent)
        : Buffer.from(String(rawContent), 'utf8');
  } else {
    const abs = path.resolve(process.cwd(), filePath);
    if (!fs.existsSync(abs)) {
      throw new Error(`Local catalog file not found: ${abs}`);
    }
    buf = fs.readFileSync(abs);
  }

  if (buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b) {
    return zlib.gunzipSync(buf).toString('utf8');
  }
  return buf.toString('utf8');
}

function detectLocalFormat(format, filePath, text) {
  const f = String(format || '').trim().toLowerCase();
  if (f && f !== 'auto') return f;

  const ext = path.extname(String(filePath || '').replace(/\.gz$/i, '')).toLowerCase();
  if (ext === '.json') return 'json';
  if (ext === '.xml') return 'xml';
  if (ext === '.tsv') return 'tsv';
  if (ext === '.csv') return 'csv';

  const trimmed = text.trimStart();
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) return 'json';
  if (trimmed.startsWith('<')) return 'xml';
  if (trimmed.split(/\r?\n/, 1)[0]?.includes('\t')) return 'tsv';
  return 'csv';
}

function extractJsonItems(parsed) {
  if (Array.isArray(parsed)) return parsed;
  if (!parsed || typeof parsed !== 'object') return [];
  if (Array.isArray(parsed.products)) return parsed.products;
  if (Array.isArray(parsed.items)) return parsed.items;
  if (Array.isArray(parsed.rows)) return parsed.rows;
  if (Array.isArray(parsed.data)) return parsed.data;
  if (Array.isArray(parsed.data?.products)) return parsed.data.products;
  if (Array.isArray(parsed.data?.items)) return parsed.data.items;
  return [];
}

function mapFlexibleLocalItem(item, defaultBrand = '') {
  if (!item || typeof item !== 'object') return null;

  const firstImg = Array.isArray(item.images)
    ? item.images[0]?.src || item.images[0]?.url || (typeof item.images[0] === 'string' ? item.images[0] : '')
    : '';
  const imageObjSrc =
    item.image && typeof item.image === 'object' ? item.image.src || item.image.url || '' : item.image;

  const variantPrice = Array.isArray(item.variants) ? item.variants[0]?.price : undefined;
  const price =
    item.price?.amount ??
    item.sale_price?.amount ??
    item.price ??
    item.sale_price ??
    item.current_price ??
    item.amount ??
    variantPrice;

  const currency =
    item.currency ||
    item.priceCurrency ||
    item.currency_code ||
    item.price?.currency ||
    item.sale_price?.currency ||
    '';

  return {
    id: item.id ? String(item.id).trim() : undefined,
    external_id: item.external_id ?? item.externalId ?? item.sku ?? null,
    name: item.name || item.title || item.product_name || '',
    brand: item.brand || item.vendor || item.brand_name || item.manufacturer || defaultBrand || '',
    price,
    currency,
    image_url:
      item.image_url ||
      item.imageUrl ||
      item.image_link ||
      imageObjSrc ||
      item.img ||
      firstImg ||
      '',
    source_url:
      item.source_url ||
      item.sourceUrl ||
      item.product_url ||
      item.official_url ||
      item.url ||
      item.link ||
      '',
    category: item.category || item.product_type || item.productType || '',
    garment_type: item.garment_type || item.garmentType || '',
    gender: item.gender || '',
    description: item.description || item.body_html || '',
    tags: item.tags || '',
    sort_order: item.sort_order ?? item.sortOrder,
    is_active: item.is_active,
  };
}

function isRowMarkedInactive(item) {
  if (!item || typeof item !== 'object') return false;
  if (item.is_active === false) return true;
  if (typeof item.is_active === 'string' && item.is_active.trim().toLowerCase() === 'false') {
    return true;
  }
  return false;
}

/**
 * Parses and normalizes a local or browser-captured catalog file (JSON, CSV, TSV, or XML)
 * into exact `public.shop_catalog` rows with Gate F currency honesty and hard-gate checks.
 */
export function parseLocalCatalogFile({
  filePath = '',
  content = undefined,
  format = 'auto',
  source = '',
  defaultBrand = '',
  declaredCurrency = null,
  defaultGender = null,
  brandFilter = null,
  maxItems = 5000,
  includeInactive = false,
  skips: externalSkips = null,
  now = undefined,
} = {}) {
  const skips = externalSkips || {
    non_apparel: 0,
    currency_unknown: 0,
    invalid_price: 0,
    invalid_image: 0,
    invalid_source_url: 0,
    missing_name: 0,
    brand_filtered: 0,
    inactive: 0,
  };

  const text = readTextOrGunzip(filePath, content);
  if (!text || !text.trim()) {
    return {
      format: format || 'unknown',
      filePath,
      rows: [],
      skips,
      totalParsed: 0,
      includedInactiveCount: 0,
    };
  }

  const resolvedFormat = detectLocalFormat(format, filePath, text);
  const stemSlug = filePath
    ? path.basename(filePath).replace(/\.(json|csv|tsv|xml)(\.gz)?$/i, '').replace(/[^a-z0-9_-]+/gi, '_')
    : 'local_import';
  const effectiveSource = source || `local_${stemSlug}`;
  const ts = now || new Date().toISOString();
  const cap = Math.max(1, Number(maxItems || 5000));
  const filterTokens = parseBrandFilterList(brandFilter);

  if (resolvedFormat === 'xml') {
    const parsed = parseAffiliateFeed({
      format: 'auto',
      content: text,
      url: filePath,
      source: effectiveSource,
      defaultBrand,
      declaredCurrency,
      defaultGender,
      brandFilter,
      maxItems: cap,
      skips,
      now: ts,
    });
    return {
      format: parsed.format,
      filePath,
      rows: parsed.rows,
      skips,
      totalParsed: parsed.totalParsed,
      includedInactiveCount: 0,
    };
  }

  let rawItems = [];
  if (resolvedFormat === 'json') {
    const doc = JSON.parse(text);
    rawItems = extractJsonItems(doc);
  } else {
    // CSV or TSV
    const firstLine = text.trimStart().split(/\r?\n/, 1)[0] || '';
    const delimiter =
      resolvedFormat === 'tsv' || firstLine.includes('\t')
        ? '\t'
        : firstLine.includes('|')
          ? '|'
          : ',';
    rawItems = parseCsvSync(text, {
      delimiter,
      columns: (headers) =>
        headers.map((h) =>
          String(h || '')
            .replace(/^\uFEFF/, '')
            .trim()
            .toLowerCase()
            .replace(/[\s-]+/g, '_')
        ),
      skip_empty_lines: true,
      trim: true,
      relax_column_count: true,
      relax_quotes: true,
    });
  }

  const rows = [];
  let includedInactiveCount = 0;

  for (let i = 0; i < rawItems.length && rows.length < cap; i++) {
    const item = rawItems[i];
    const mapped = mapFlexibleLocalItem(item, defaultBrand);
    if (!mapped) continue;

    const markedInactive = isRowMarkedInactive(mapped);
    if (markedInactive && !includeInactive) {
      skips.inactive = (skips.inactive || 0) + 1;
      continue;
    }

    if (filterTokens.length > 0 && !matchesBrandFilter(mapped.brand || defaultBrand, filterTokens)) {
      skips.brand_filtered = (skips.brand_filtered || 0) + 1;
      continue;
    }

    const row = normalizeCatalogRow(
      {
        ...mapped,
        source: effectiveSource,
        sort_order: mapped.sort_order ?? rows.length * 10,
        is_active: true,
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

    if (row) {
      if (markedInactive) includedInactiveCount += 1;
      rows.push(row);
    }
  }

  return {
    format: resolvedFormat,
    filePath,
    rows: deduplicateRows(rows),
    skips,
    totalParsed: rawItems.length,
    includedInactiveCount,
  };
}

function fileAllRowsMarkedInactive(absPath) {
  try {
    if (!/\.json(\.gz)?$/i.test(absPath)) return false;
    const text = readTextOrGunzip(absPath);
    const items = extractJsonItems(JSON.parse(text));
    return items.length > 0 && items.every((item) => isRowMarkedInactive(item));
  } catch {
    return false;
  }
}

/**
 * Loads and normalizes all `localCatalogFiles` configured on a registry brand entry.
 * For staged feeds where every row has `is_active: false` (e.g. `data/shop_catalog_boss.json`),
 * automatically activates rows unless `options.includeInactive === false`.
 */
export function loadLocalRepoBrandCatalog(brandConfig, options = {}) {
  const files = Array.isArray(brandConfig?.localCatalogFiles)
    ? brandConfig.localCatalogFiles
    : [];
  const maxItems = Math.max(1, Number(options.maxItems ?? brandConfig?.maxItems ?? 500));
  const source = options.source || `local_repo_${brandConfig?.slug || 'brand'}`;
  const skips = {
    non_apparel: 0,
    currency_unknown: 0,
    invalid_price: 0,
    invalid_image: 0,
    invalid_source_url: 0,
    missing_name: 0,
    brand_filtered: 0,
    inactive: 0,
  };

  if (files.length === 0) {
    return {
      status: 'no_local_files',
      rows: [],
      skips,
      filesLoaded: [],
      includedInactiveCount: 0,
    };
  }

  const allRows = [];
  const filesLoaded = [];
  let includedInactiveCount = 0;

  for (const relPath of files) {
    if (allRows.length >= maxItems) break;
    const absPath = path.resolve(process.cwd(), relPath);
    if (!fs.existsSync(absPath)) continue;

    // Auto-detect all-inactive staged feeds (e.g. shop_catalog_boss.json) when includeInactive is unset
    const effectiveIncludeInactive =
      typeof options.includeInactive === 'boolean'
        ? options.includeInactive
        : fileAllRowsMarkedInactive(absPath);

    const parsed = parseLocalCatalogFile({
      filePath: relPath,
      source,
      defaultBrand: brandConfig?.name || '',
      declaredCurrency: options.declaredCurrency ?? brandConfig?.currency ?? null,
      defaultGender: options.defaultGender ?? brandConfig?.defaultGender ?? null,
      brandFilter: options.brandFilter ?? null,
      maxItems: maxItems - allRows.length,
      includeInactive: effectiveIncludeInactive,
      skips,
      now: options.now,
    });

    allRows.push(...parsed.rows);
    includedInactiveCount += parsed.includedInactiveCount;
    filesLoaded.push({
      filePath: relPath,
      rowCount: parsed.rows.length,
      includedInactiveCount: parsed.includedInactiveCount,
    });
  }

  const deduped = deduplicateRows(allRows).slice(0, maxItems);
  return {
    status: deduped.length > 0 ? 'ok' : filesLoaded.length === 0 ? 'no_local_files' : 'empty',
    rows: deduped,
    skips,
    filesLoaded,
    includedInactiveCount,
  };
}
