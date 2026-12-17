#!/usr/bin/env node
/**
 * scripts/upload-shop-images-to-supabase.js
 *
 * Uploads the locally vendored white-bg product shots (assets/shop/) to the
 * Supabase `shop-catalog` storage bucket and upserts matching rows into the
 * `shop_catalog` table — so the 1.4GB local bundle can be deleted from the
 * app without losing the images.
 *
 * Source of truth: assets/shop/manifest.json (written by
 * scripts/vendor-shop-images.py). Each entry:
 *   { id, file, brand, name, price, currency, garmentType,
 *     description, sourceUrl, image }
 *
 * Storage layout:  vendored/{zara|massimo}/{file}
 * Table source:    'vendored-white-bg'
 *
 * Usage:
 *   node scripts/upload-shop-images-to-supabase.js --dry-run [--limit 5] [--brand zara]
 *   node scripts/upload-shop-images-to-supabase.js --limit 5   # real upload, 5 files
 *   node scripts/upload-shop-images-to-supabase.js             # full upload (~4k files)
 *   node scripts/upload-shop-images-to-supabase.js --force     # re-upload even if present
 *
 * Env (via .env or shell):
 *   SUPABASE_URL (or EXPO_PUBLIC_SUPABASE_URL)
 *   SUPABASE_SERVICE_KEY  (service_role — required for storage upload + table write)
 *   SHOP_STORAGE_TARGET_BYTES (default 800000000, leaving room for normal uploads)
 *
 * An apply checks projected project-wide Storage use before uploading. Include
 * other projects in the budget when they share the organization's quota.
 * The dry run can estimate local upload bytes without a service key.
 * Safe to re-run: existing storage objects are skipped (unless --force) and
 * table writes use upsert on id.
 */

'use strict';

const fs = require('fs');
const { stat } = require('fs/promises');
const path = require('path');
const { createClient } = require('@supabase/supabase-js');

const ROOT = path.join(__dirname, '..');
const MANIFEST = path.join(ROOT, 'assets', 'shop', 'manifest.json');
const BUCKET = 'shop-catalog';
const SOURCE = 'vendored-white-bg';
const DEFAULT_STORAGE_TARGET_BYTES = 800_000_000;

function garmentToCategory(garmentType) {
  switch ((garmentType || '').toLowerCase()) {
    case 'upper_body':
      return 'tops';
    case 'lower_body':
      return 'bottoms';
    case 'shoes':
      return 'shoes';
    case 'dresses':
      return 'dresses';
    case 'outfit':
      return 'outfits';
    case 'accessory':
      return 'accessories';
    default:
      return 'tops';
  }
}

function brandDir(brand) {
  const b = (brand || '').toLowerCase();
  if (b.includes('zara')) return 'zara';
  return 'massimo';
}

async function readStorageInventory(storage) {
  const { data: buckets, error: bucketError } = await storage.listBuckets();
  if (bucketError) throw new Error(`Cannot list storage buckets: ${bucketError.message}`);
  if (!buckets.some((bucket) => bucket.id === BUCKET)) {
    throw new Error(`Storage bucket '${BUCKET}' is missing.`);
  }

  let bytes = 0;
  const existing = new Set();
  for (const bucket of buckets) {
    let cursor;
    for (;;) {
      const { data, error } = await storage.from(bucket.id).listV2({
        limit: 1000,
        cursor,
        with_delimiter: false,
        noncurrentVersions: 'include',
      });
      if (error) throw new Error(`Cannot inventory ${bucket.id}: ${error.message}`);
      for (const file of data.objects) {
        const size = file.metadata?.size;
        if (!Number.isSafeInteger(size) || size < 0) {
          throw new Error(`Unknown size for object in ${bucket.id}: ${file.name}`);
        }
        bytes += size;
        if (bucket.id === BUCKET && !file.archived_at) {
          existing.add(file.key ?? file.name);
        }
      }
      if (!data.hasNext) break;
      if (!data.nextCursor || data.nextCursor === cursor) {
        throw new Error(`Invalid pagination cursor for ${bucket.id}.`);
      }
      cursor = data.nextCursor;
    }
  }
  return { bytes, existing };
}

function checkStorageBudget({ bytes, existing }, files, { force, targetBytes }) {
  // Budget the full write even for replacements. Versioned or in-progress
  // replacements can leave both copies consuming space.
  let uploadBytes = 0;
  for (const file of files) {
    if (!file || (!force && existing.has(file.storagePath))) continue;
    uploadBytes += file.size;
  }
  const projectedBytes = bytes + uploadBytes;
  return {
    uploadBytes,
    projectedBytes,
    exceedsTarget: uploadBytes > 0 && projectedBytes > targetBytes,
  };
}

async function main() {
  require('dotenv').config({ quiet: true });
  const argv = process.argv.slice(2);
  const dryRun = argv.includes('--dry-run');
  const force = argv.includes('--force');
  const limitIndex = argv.indexOf('--limit');
  const limit = limitIndex === -1 ? Infinity : Number(argv[limitIndex + 1]);
  const brandIndex = argv.indexOf('--brand');
  const brand = brandIndex === -1 ? null : argv[brandIndex + 1]?.toLowerCase();
  if (limitIndex !== -1 && (!Number.isSafeInteger(limit) || limit < 1)) {
    throw new Error('--limit requires a positive integer.');
  }
  if (brandIndex !== -1 && !['zara', 'massimo'].includes(brand)) {
    throw new Error('--brand requires zara or massimo.');
  }

  const supabaseUrl = process.env.SUPABASE_URL || process.env.EXPO_PUBLIC_SUPABASE_URL;
  const serviceKey = process.env.SUPABASE_SERVICE_KEY || process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!supabaseUrl || (!dryRun && !serviceKey)) {
    throw new Error('Missing SUPABASE_URL or storage service key.');
  }
  const targetBytes = Number(process.env.SHOP_STORAGE_TARGET_BYTES ?? DEFAULT_STORAGE_TARGET_BYTES);
  if (!Number.isSafeInteger(targetBytes) || targetBytes < 1) {
    throw new Error('SHOP_STORAGE_TARGET_BYTES requires a positive byte count.');
  }

  if (!fs.existsSync(MANIFEST)) {
    console.error(`Manifest not found: ${MANIFEST}`);
    process.exit(1);
  }
  const manifest = JSON.parse(fs.readFileSync(MANIFEST, 'utf-8'));
  console.log(`Manifest entries: ${manifest.length}`);

  let entries = manifest.filter((e) => e && e.id && (e.file || e.image));
  if (brand) {
    entries = entries.filter((e) => brandDir(e.brand) === brand);
    console.log(`Brand filter '${brand}': ${entries.length} entries`);
  }
  if (Number.isFinite(limit)) entries = entries.slice(0, limit);

  let missing = 0;
  const files = [];
  for (const entry of entries) {
    const dir = brandDir(entry.brand);
    const file = entry.file || path.basename(entry.image || '');
    const localPath = path.join(ROOT, 'assets', 'shop', dir, file);
    const info = await stat(localPath).catch((error) => {
      if (error.code !== 'ENOENT') throw error;
    });
    if (!info?.isFile()) {
      missing += 1;
      if (missing <= 10) console.warn(`  skip (missing file): ${localPath}`);
      files.push(null);
      continue;
    }
    files.push({ localPath, storagePath: `vendored/${dir}/${file}`, size: info.size });
  }

  const supabase = createClient(
    supabaseUrl,
    serviceKey || process.env.EXPO_PUBLIC_SUPABASE_ANON_KEY || 'dry-run',
  );
  const inventory = serviceKey
    ? await readStorageInventory(supabase.storage)
    : { bytes: 0, existing: new Set() };
  const { uploadBytes, projectedBytes, exceedsTarget } = checkStorageBudget(
    inventory, files, { force, targetBytes },
  );
  if (serviceKey) {
    console.log(`Project storage: ${inventory.bytes} bytes. Projected: ${projectedBytes} bytes. Target: ${targetBytes} bytes.`);
  }
  console.log(`Planned upload: ${uploadBytes} bytes${serviceKey ? '' : ' (before checking existing objects)'}.`);
  if (exceedsTarget) {
    const message = 'This batch exceeds the storage target. Use a smaller --limit or free storage before uploading.';
    if (!dryRun) throw new Error(message);
    console.warn(message);
  }

  const CONCURRENCY = parseInt(process.env.UPLOAD_CONCURRENCY || '10', 10) || 10;
  const rows = new Array(entries.length).fill(null);
  const bucket = supabase.storage.from(BUCKET);
  let uploaded = 0;
  let skipped = 0;
  let failed = 0;
  let done = 0;

  async function processOne(entry, i) {
    const file = files[i];
    if (!file) return;
    const { localPath, storagePath, size } = file;

    if (!force && inventory.existing.has(storagePath)) {
      skipped += 1;
    } else if (!dryRun) {
      const buffer = fs.readFileSync(localPath);
      if (buffer.length !== size) {
        failed += 1;
        console.error(`  skip (size changed after preflight): ${localPath}`);
        return;
      }
      const { error } = await bucket.upload(
        storagePath, buffer, { contentType: 'image/jpeg', upsert: force },
      );
      if (error) {
        failed += 1;
        console.error(`  upload failed ${storagePath}: ${error.message}`);
        return;
      }
      uploaded += 1;
    }

    rows[i] = {
      id: entry.id,
      brand: entry.brand || '',
      name: entry.name || entry.id,
      price: typeof entry.price === 'number' ? entry.price : 0,
      currency: entry.currency || 'EUR',
      category: garmentToCategory(entry.garmentType),
      garment_type: entry.garmentType || 'upper_body',
      description: entry.description || '',
      image_url: bucket.getPublicUrl(storagePath).data.publicUrl,
      source_url: entry.sourceUrl || '',
      source: SOURCE,
      is_active: true,
      sort_order: i,
      last_seen_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };
  }

  // Worker pool: CONCURRENCY parallel uploads.
  async function worker(pool) {
    for (;;) {
      const i = pool.next++;
      if (i >= entries.length) return;
      await processOne(entries[i], i);
      done += 1;
      if (done % 200 === 0) {
        console.log(`  … ${done}/${entries.length} (uploaded: ${uploaded}, skipped: ${skipped})`);
      }
    }
  }
  const pool = { next: 0 };
  await Promise.all(
    Array.from({ length: Math.min(CONCURRENCY, entries.length) }, () => worker(pool)),
  );

  const validRows = rows.filter(Boolean);
  console.log(`\nFiles — uploaded: ${uploaded}, already present: ${skipped}, missing: ${missing}`);
  console.log(`Rows to upsert: ${validRows.length}`);

  if (dryRun) {
    console.log('[dry-run] No writes performed. First row preview:');
    console.log(JSON.stringify(validRows[0], null, 2));
    return;
  }

  const BATCH = 100;
  let total = 0;
  for (let i = 0; i < validRows.length; i += BATCH) {
    const batch = validRows.slice(i, i + BATCH);
    const { error } = await supabase.from('shop_catalog').upsert(batch, { onConflict: 'id' });
    if (error) {
      console.error(`\nDB upsert failed at batch ${i / BATCH + 1}:`, error.message);
      process.exit(1);
    }
    total += batch.length;
    console.log(`  upserted ${total}/${validRows.length}`);
  }

  console.log(`\nDone — ${uploaded} files uploaded, ${total} shop_catalog rows upserted (source='${SOURCE}').`);
  if (failed > 0) throw new Error(`${failed} files could not be uploaded.`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
