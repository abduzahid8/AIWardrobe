import 'dotenv/config';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import sharp from 'sharp';
import { createClient } from '@supabase/supabase-js';
import {
  deduplicateRows,
  normalizeBrandToken,
  normalizeCatalogRow,
} from './normalizer.mjs';
import {
  getR2ConfigFromEnv,
  optimizeCatalogImageJpeg,
  r2HeadObject,
  r2PutObject,
} from './r2-storage.mjs';
import { upsertCatalogBatches } from './sync.mjs';
import {
  classifyProductImageBatch,
  pickBestProductOnlyImage,
} from './vision-filter.mjs';

const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.avif']);
const PRODUCT_ONLY_SOURCE_SUFFIX = '-r2-product-only-no-model';
const PRODUCT_ONLY_DESC_TAG = 'product-only · clean background';

export function parseCliArgs(argv = []) {
  const args = {
    inputDir: '',
    catalogJson: [],
    maxItems: 100,
    concurrency: 4,
    r2Prefix: 'catalog/product-only',
    uploadR2: false,
    applySupabase: false,
    outDir: '',
    contactSheet: false,
    dryRun: true,
  };

  let explicitDryRun = false;

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--input-dir' && argv[i + 1]) {
      args.inputDir = argv[++i];
    } else if (token === '--catalog-json' && argv[i + 1]) {
      args.catalogJson.push(...argv[++i].split(',').map((s) => s.trim()).filter(Boolean));
    } else if (token === '--max-items' && argv[i + 1]) {
      args.maxItems = Math.max(1, Number.parseInt(argv[++i], 10) || 100);
    } else if (token === '--concurrency' && argv[i + 1]) {
      args.concurrency = Math.max(1, Number.parseInt(argv[++i], 10) || 4);
    } else if (token === '--r2-prefix' && argv[i + 1]) {
      args.r2Prefix = argv[++i].trim().replace(/^\/+|\/+$/g, '') || 'catalog/product-only';
    } else if (token === '--upload-r2') {
      args.uploadR2 = true;
    } else if (token === '--apply-supabase') {
      args.applySupabase = true;
    } else if (token === '--out-dir' && argv[i + 1]) {
      args.outDir = argv[++i];
    } else if (token === '--contact-sheet') {
      args.contactSheet = true;
    } else if (token === '--dry-run') {
      explicitDryRun = true;
      args.dryRun = true;
    }
  }

  // Safe default: dryRun is true unless --upload-r2 or --apply-supabase is passed (and explicit --dry-run always wins)
  args.dryRun = explicitDryRun ? true : !(args.uploadR2 || args.applySupabase);
  if (args.dryRun) {
    args.uploadR2 = false;
    args.applySupabase = false;
  }
  return args;
}

function collectLocalImages(dirPath, maxItems) {
  const absDir = path.resolve(process.cwd(), dirPath);
  if (!fs.existsSync(absDir)) {
    throw new Error(`Input directory not found: ${absDir}`);
  }
  const found = [];
  const walk = (current) => {
    if (found.length >= maxItems) return;
    const entries = fs.readdirSync(current, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (found.length >= maxItems) return;
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile() && IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
        found.push(full);
      }
    }
  };
  walk(absDir);
  return found;
}

function slugSafe(value, maxLen = 48) {
  const s = normalizeBrandToken(value).replace(/\s+/g, '-').slice(0, maxLen).replace(/^-+|-+$/g, '');
  return s || 'item';
}

function ensureProductOnlySource(rawSource) {
  const base = String(rawSource || 'catalog-hub').trim() || 'catalog-hub';
  if (base.endsWith(PRODUCT_ONLY_SOURCE_SUFFIX)) return base;
  return `${base}${PRODUCT_ONLY_SOURCE_SUFFIX}`;
}

function ensureProductOnlyDescription(rawDesc) {
  const trimmed = String(rawDesc || '').trim();
  if (/product[-\s]?only/i.test(trimmed) && /clean\s+background/i.test(trimmed)) {
    return trimmed;
  }
  return trimmed ? `${trimmed} | ${PRODUCT_ONLY_DESC_TAG}` : PRODUCT_ONLY_DESC_TAG;
}

function extractRowCandidateUrls(row) {
  const urls = [];
  if (row?.image_url) urls.push(row.image_url);
  if (row?.imageUrl) urls.push(row.imageUrl);
  for (const field of [row?.alt_images, row?.candidate_images, row?.images]) {
    if (Array.isArray(field)) {
      for (const entry of field) {
        if (typeof entry === 'string') urls.push(entry);
        else if (entry && typeof entry === 'object') urls.push(entry.src || entry.url || '');
      }
    }
  }
  return urls.filter((u) => typeof u === 'string' && u.trim().length > 0);
}

/**
 * Generates a JPEG contact sheet grid from passing or rejected image buffers/paths
 * for rapid human visual QA.
 */
export async function buildContactSheet(
  items,
  outPath,
  { cols = 5, thumbSize = 200, padding = 10, maxTiles = 50 } = {}
) {
  const slice = (Array.isArray(items) ? items : []).slice(0, maxTiles);
  if (slice.length === 0) return null;

  const actualCols = Math.min(cols, slice.length);
  const rows = Math.ceil(slice.length / actualCols);
  const canvasWidth = actualCols * thumbSize + (actualCols + 1) * padding;
  const canvasHeight = rows * thumbSize + (rows + 1) * padding;

  const composites = [];
  for (let i = 0; i < slice.length; i++) {
    const item = slice[i];
    const input = item?.buffer || (item?.path && fs.existsSync(item.path) ? item.path : null);
    if (!input) continue;
    try {
      const thumb = await sharp(input, { limitInputPixels: 50_000_000 })
        .rotate()
        .resize(thumbSize, thumbSize, {
          fit: 'contain',
          background: { r: 245, g: 245, b: 245, alpha: 1 },
        })
        .jpeg({ quality: 80 })
        .toBuffer();

      const col = i % actualCols;
      const row = Math.floor(i / actualCols);
      composites.push({
        input: thumb,
        left: padding + col * (thumbSize + padding),
        top: padding + row * (thumbSize + padding),
      });
    } catch {
      // Skip undecodable thumbnail
    }
  }

  if (composites.length === 0) return null;

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  await sharp({
    create: {
      width: canvasWidth,
      height: canvasHeight,
      channels: 3,
      background: { r: 255, g: 255, b: 255 },
    },
  })
    .composite(composites)
    .jpeg({ quality: 82 })
    .toFile(outPath);

  return {
    path: outPath,
    tileCount: composites.length,
    width: canvasWidth,
    height: canvasHeight,
  };
}

function writeOutJson(outDir, filename, payload) {
  if (!outDir) return;
  const absDir = path.resolve(process.cwd(), outDir);
  fs.mkdirSync(absDir, { recursive: true });
  fs.writeFileSync(path.join(absDir, filename), `${JSON.stringify(payload, null, 2)}\n`);
}

async function uploadToR2IfEnabled(buffer, key, opts) {
  const opt = await optimizeCatalogImageJpeg(buffer);
  const cleanKey = `${opts.r2Prefix}/${key}-${opt.sha256.slice(0, 12)}.jpg`;
  const r2Config = opts.r2Config || getR2ConfigFromEnv();

  if (!opts.uploadR2 || opts.dryRun) {
    return {
      key: cleanKey,
      sha256: opt.sha256,
      bytes: opt.bytes,
      uploaded: false,
      skippedExisting: false,
      publicUrl: r2Config.publicUrl ? `${r2Config.publicUrl}/${cleanKey}` : null,
    };
  }

  const head = await r2HeadObject(cleanKey, { config: r2Config, fetchImpl: opts.r2Fetch || fetch });
  if (head.exists) {
    return {
      key: cleanKey,
      sha256: opt.sha256,
      bytes: opt.bytes,
      uploaded: false,
      skippedExisting: true,
      publicUrl: head.publicUrl,
    };
  }

  const put = await r2PutObject(cleanKey, opt.buffer, {
    contentType: 'image/jpeg',
    config: r2Config,
    fetchImpl: opts.r2Fetch || fetch,
  });
  return {
    key: cleanKey,
    sha256: put.sha256,
    bytes: put.bytes,
    uploaded: true,
    skippedExisting: false,
    publicUrl: put.publicUrl,
  };
}

/**
 * Runs the product-only vision filter -> Cloudflare R2 upload -> Supabase upsert pipeline.
 */
export async function runFilterAndPublish(rawOptions = {}) {
  const opts = {
    inputDir: '',
    catalogJson: [],
    maxItems: 100,
    concurrency: 4,
    r2Prefix: 'catalog/product-only',
    uploadR2: false,
    applySupabase: false,
    outDir: '',
    contactSheet: false,
    dryRun: true,
    ...rawOptions,
  };

  if (rawOptions.dryRun === true) {
    opts.dryRun = true;
    opts.uploadR2 = false;
    opts.applySupabase = false;
  } else if (rawOptions.uploadR2 === true || rawOptions.applySupabase === true) {
    opts.dryRun = false;
  }

  const startedAt = new Date().toISOString();
  const passedCatalogRows = [];
  const rejectedItems = [];
  const passedSheetTiles = [];
  const rejectedSheetTiles = [];

  let totalInspected = 0;
  let r2Uploaded = 0;
  let r2SkippedExisting = 0;
  let supabaseUpserted = 0;

  // Mode 1: Local image directory scan (--input-dir)
  if (opts.inputDir) {
    const imagePaths = collectLocalImages(opts.inputDir, opts.maxItems);
    const batchResults = await classifyProductImageBatch(imagePaths, {
      concurrency: opts.concurrency,
      ...(opts.visionOptions || {}),
    });

    for (const res of batchResults) {
      totalInspected += 1;
      const relName = path.relative(process.cwd(), res.path);
      if (res.pass) {
        try {
          const buf = fs.readFileSync(res.path);
          const r2Res = await uploadToR2IfEnabled(
            buf,
            `local/${slugSafe(path.basename(res.path, path.extname(res.path)))}`,
            opts
          );
          if (r2Res.uploaded) r2Uploaded += 1;
          if (r2Res.skippedExisting) r2SkippedExisting += 1;

          passedCatalogRows.push({
            file: relName,
            verdict: res.verdict,
            r2Key: r2Res.key,
            r2PublicUrl: r2Res.publicUrl,
            sha256: r2Res.sha256,
            bytes: r2Res.bytes,
            metrics: res.metrics,
          });
          if (opts.contactSheet) passedSheetTiles.push({ path: res.path });
        } catch (err) {
          rejectedItems.push({
            file: relName,
            verdict: 'reject_upload_error',
            reasons: [err?.message || String(err)],
            metrics: res.metrics,
          });
          if (opts.contactSheet) rejectedSheetTiles.push({ path: res.path });
        }
      } else {
        rejectedItems.push({
          file: relName,
          verdict: res.verdict,
          reasons: res.reasons,
          metrics: res.metrics,
        });
        if (opts.contactSheet) rejectedSheetTiles.push({ path: res.path });
      }
    }
  }

  // Mode 2: Catalog JSON filtering & R2 re-hosting (--catalog-json)
  if (Array.isArray(opts.catalogJson) && opts.catalogJson.length > 0) {
    const rawRows = [];
    for (const fileSpec of opts.catalogJson) {
      const abs = path.resolve(process.cwd(), fileSpec);
      if (!fs.existsSync(abs)) {
        throw new Error(`Catalog JSON file not found: ${abs}`);
      }
      const parsed = JSON.parse(fs.readFileSync(abs, 'utf8'));
      const list = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.products)
          ? parsed.products
          : Array.isArray(parsed?.items)
            ? parsed.items
            : [];
      for (const item of list) {
        if (rawRows.length >= opts.maxItems) break;
        rawRows.push(item);
      }
    }

    let cursor = 0;
    const worker = async () => {
      while (cursor < rawRows.length) {
        const row = rawRows[cursor++];
        totalInspected += 1;
        const candidates = extractRowCandidateUrls(row);
        if (candidates.length === 0) {
          rejectedItems.push({
            id: row?.id || null,
            brand: row?.brand || null,
            name: row?.name || null,
            verdict: 'reject_no_candidate_images',
            reasons: ['no_https_image_candidates'],
          });
          continue;
        }

        const picked = await pickBestProductOnlyImage(candidates, {
          ...(opts.visionOptions || {}),
          fetch: opts.fetch,
        });

        if (!picked.pass || !picked.buffer) {
          rejectedItems.push({
            id: row?.id || null,
            brand: row?.brand || null,
            name: row?.name || null,
            image_url: row?.image_url || null,
            verdict: picked.classification?.verdict || 'reject_fetch_or_vision',
            reasons: picked.classification?.reasons || ['no_candidate_passed'],
            attemptedCount: picked.attemptedCount,
            attempts: picked.attempts,
          });
          if (opts.contactSheet && picked.lastBuffer) {
            rejectedSheetTiles.push({ buffer: picked.lastBuffer });
          }
          continue;
        }

        const brandSlug = slugSafe(row.brand || 'brand', 32);
        const itemSlug = slugSafe(row.id || row.name || 'item', 48);
        let r2Res;
        try {
          r2Res = await uploadToR2IfEnabled(picked.buffer, `${brandSlug}/${itemSlug}`, opts);
        } catch (err) {
          rejectedItems.push({
            id: row?.id || null,
            brand: row?.brand || null,
            name: row?.name || null,
            image_url: picked.url || row?.image_url || null,
            verdict: 'reject_upload_error',
            reasons: [err?.message || String(err)],
          });
          if (opts.contactSheet) rejectedSheetTiles.push({ buffer: picked.buffer });
          continue;
        }
        if (r2Res.uploaded) r2Uploaded += 1;
        if (r2Res.skippedExisting) r2SkippedExisting += 1;

        const finalImageUrl = r2Res.publicUrl && opts.uploadR2 ? r2Res.publicUrl : picked.url;
        const skips = {};
        const normalized = normalizeCatalogRow(
          {
            ...row,
            image_url: finalImageUrl,
            source: ensureProductOnlySource(row.source),
            description: ensureProductOnlyDescription(row.description),
            is_active: true,
          },
          {
            declaredCurrency: row.currency || null,
            source: ensureProductOnlySource(row.source),
            defaultBrand: row.brand || '',
            defaultGender: row.gender || null,
            now: startedAt,
          },
          skips
        );

        if (!normalized) {
          rejectedItems.push({
            id: row?.id || null,
            brand: row?.brand || null,
            name: row?.name || null,
            verdict: 'reject_normalizer_gate',
            reasons: Object.keys(skips),
          });
          continue;
        }

        passedCatalogRows.push(normalized);
        if (opts.contactSheet) passedSheetTiles.push({ buffer: picked.buffer });
      }
    };

    const workers = Array.from(
      { length: Math.min(opts.concurrency, Math.max(1, rawRows.length)) },
      () => worker()
    );
    await Promise.all(workers);
  }

  // Deduplicate catalog rows (only in catalog-json mode where rows have `id`)
  const finalPassed =
    opts.catalogJson.length > 0 ? deduplicateRows(passedCatalogRows) : passedCatalogRows;

  // Optional Supabase upsert (--apply-supabase)
  if (opts.applySupabase && !opts.dryRun && opts.catalogJson.length > 0 && finalPassed.length > 0) {
    let client = opts.supabaseClient || null;
    if (!client) {
      const url = process.env.SUPABASE_URL || process.env.EXPO_PUBLIC_SUPABASE_URL;
      const key = process.env.SUPABASE_SERVICE_KEY;
      if (!url || !key) {
        throw new Error('SUPABASE_URL and SUPABASE_SERVICE_KEY are required when running with --apply-supabase.');
      }
      client = createClient(url, key);
    }
    supabaseUpserted = await upsertCatalogBatches(client, finalPassed, 100);
  }

  const verdictCounts = {};
  for (const r of rejectedItems) {
    verdictCounts[r.verdict] = (verdictCounts[r.verdict] || 0) + 1;
  }
  verdictCounts.pass_product_only = finalPassed.length;

  let passedSheet = null;
  let rejectedSheet = null;
  if (opts.contactSheet && opts.outDir) {
    const absOut = path.resolve(process.cwd(), opts.outDir);
    passedSheet = await buildContactSheet(passedSheetTiles, path.join(absOut, 'qa_passed_sheet.jpg'));
    rejectedSheet = await buildContactSheet(rejectedSheetTiles, path.join(absOut, 'qa_rejected_sheet.jpg'));
  }

  const report = {
    startedAt,
    finishedAt: new Date().toISOString(),
    dryRun: opts.dryRun,
    uploadR2: Boolean(opts.uploadR2 && !opts.dryRun),
    applySupabase: Boolean(opts.applySupabase && !opts.dryRun),
    r2Prefix: opts.r2Prefix,
    totalInspected,
    passedCount: finalPassed.length,
    rejectedCount: rejectedItems.length,
    passRate: totalInspected > 0 ? Math.round((finalPassed.length / totalInspected) * 10000) / 10000 : 0,
    verdictCounts,
    r2Uploaded,
    r2SkippedExisting,
    supabaseUpserted,
    contactSheets: {
      passed: passedSheet?.path || null,
      rejected: rejectedSheet?.path || null,
    },
  };

  if (opts.outDir) {
    writeOutJson(opts.outDir, 'filter_report.json', report);
    writeOutJson(opts.outDir, 'passed_catalog_r2.json', finalPassed);
    writeOutJson(opts.outDir, 'rejected_items.json', rejectedItems);
  }

  return {
    report,
    passed: finalPassed,
    rejected: rejectedItems,
  };
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2));
  if (!args.inputDir && args.catalogJson.length === 0) {
    console.error(
      'Usage: node scripts/catalog-hub/filter-and-publish-r2.mjs (--input-dir <dir> | --catalog-json <file1,file2>) [--max-items 100] [--concurrency 4] [--r2-prefix catalog/product-only] [--upload-r2] [--apply-supabase] [--out-dir <dir>] [--contact-sheet] [--dry-run]'
    );
    process.exit(1);
  }
  const { report } = await runFilterAndPublish(args);
  console.log(
    `Vision Filter & Publish (${report.dryRun ? 'DRY-RUN' : 'LIVE'}): inspected=${report.totalInspected} passed=${report.passedCount} rejected=${report.rejectedCount} r2Uploaded=${report.r2Uploaded} r2SkippedExisting=${report.r2SkippedExisting} supabaseUpserted=${report.supabaseUpserted}`
  );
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
