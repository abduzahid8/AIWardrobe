#!/usr/bin/env node
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const DEFAULT_ENV_FILE = '/Users/v.zahid/AIWardrobe/.env';
const DOWNLOAD_TIMEOUT_MS = 15000;
const MAX_DOWNLOAD_ATTEMPTS = 2; // initial + 1 retry

const SLOT_ALIASES = new Map([
  ['top', 'top'],
  ['tops', 'top'],
  ['shirt', 'top'],
  ['tshirt', 'top'],
  ['t-shirt', 'top'],
  ['blouse', 'top'],
  ['sweater', 'top'],
  ['knitwear', 'top'],
  ['outerwear', 'outerwear'],
  ['layer', 'outerwear'],
  ['jacket', 'outerwear'],
  ['coat', 'outerwear'],
  ['blazer', 'outerwear'],
  ['bottom', 'bottom'],
  ['bottoms', 'bottom'],
  ['pants', 'bottom'],
  ['trousers', 'bottom'],
  ['jeans', 'bottom'],
  ['skirt', 'bottom'],
  ['shorts', 'bottom'],
  ['shoes', 'shoes'],
  ['shoe', 'shoes'],
  ['footwear', 'shoes'],
  ['sneakers', 'shoes'],
  ['boots', 'shoes'],
]);

export function normalizeSlot(rawSlot) {
  const key = String(rawSlot || '').trim().toLowerCase();
  if (!key) return 'unknown';
  return SLOT_ALIASES.get(key) || key;
}

export function safeSlug(text, maxLen = 40) {
  const cleaned = String(text || '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  const sliced = cleaned.slice(0, maxLen).replace(/_+$/g, '');
  return sliced || 'item';
}

export function detectImageExt(contentType, buffer) {
  if (buffer && buffer.length >= 12) {
    if (buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
      return 'jpg';
    }
    if (
      buffer[0] === 0x89 &&
      buffer[1] === 0x50 &&
      buffer[2] === 0x4e &&
      buffer[3] === 0x47 &&
      buffer[4] === 0x0d &&
      buffer[5] === 0x0a &&
      buffer[6] === 0x1a &&
      buffer[7] === 0x0a
    ) {
      return 'png';
    }
    if (
      buffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
      buffer.subarray(8, 12).toString('ascii') === 'WEBP'
    ) {
      return 'webp';
    }
    if (
      buffer.subarray(0, 6).toString('ascii') === 'GIF87a' ||
      buffer.subarray(0, 6).toString('ascii') === 'GIF89a'
    ) {
      return 'gif';
    }
    if (buffer.subarray(4, 8).toString('ascii') === 'ftyp') {
      const brand = buffer.subarray(8, 12).toString('ascii');
      if (brand === 'avif' || brand === 'avis') return 'avif';
    }
  }

  const ct = String(contentType || '').split(';')[0].trim().toLowerCase();
  if (ct === 'image/jpeg' || ct === 'image/jpg') return 'jpg';
  if (ct === 'image/png') return 'png';
  if (ct === 'image/webp') return 'webp';
  if (ct === 'image/gif') return 'gif';
  if (ct === 'image/avif') return 'avif';
  return 'jpg';
}

export function sanitizePayload(value) {
  if (Array.isArray(value)) {
    return value.map((v) => sanitizePayload(v));
  }
  if (value && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      if (/(^|_)(token|secret|password|authorization|apikey|api_key|user_id|userid|email|phone)$/i.test(k) ||
          /^(access_token|refresh_token|service_key|anon_key)$/i.test(k)) {
        continue;
      }
      out[k] = sanitizePayload(v);
    }
    return out;
  }
  return value;
}

export function extractDiagnostics(payload) {
  const diag = payload?.diagnostics && typeof payload.diagnostics === 'object' ? payload.diagnostics : {};
  return {
    composerModel: diag.composerModel ?? payload?.composerModel ?? null,
    editorModel: diag.editorModel ?? payload?.editorModel ?? null,
    latencyMs: diag.latencyMs ?? payload?.latencyMs ?? null,
    showroomSlotCounts: diag.showroomSlotCounts ?? null,
    showroomRenderedCount: diag.showroomRenderedCount ?? null,
    visualAtelierStatus: diag.visualAtelierStatus ?? payload?.visualStatus ?? null,
    editorScores: diag.editorScores ?? null,
  };
}

export function extractItemsFromPayload(payload, meta = {}) {
  const outfits = Array.isArray(payload?.outfits) ? payload.outfits : [];
  const engineVersion = payload?.engineVersion ?? payload?.engine ?? null;
  const visualStatus = payload?.visualStatus ?? payload?.diagnostics?.visualAtelierStatus ?? null;
  const diagnostics = extractDiagnostics(payload);
  const records = [];

  for (let outfitIndex = 0; outfitIndex < outfits.length; outfitIndex += 1) {
    const outfit = outfits[outfitIndex] || {};
    const outfitId = String(outfit.id || outfit.outfitId || `outfit_${outfitIndex + 1}`);
    const direction = String(outfit.direction || outfit.title || outfit.styleDirection || '');
    const items = Array.isArray(outfit.items) ? outfit.items.slice(0, 4) : [];

    for (let itemPos = 0; itemPos < items.length; itemPos += 1) {
      const item = items[itemPos] || {};
      const slot = normalizeSlot(item.macroCategory || item.slot || item.type || item.category || item.role);
      const itemId = String(item.id || item.itemId || item.sku || item.productId || '');
      const name = String(item.name || item.title || '');
      const brand = String(item.brand || '');
      const price = item.price ?? null;
      const currency = String(item.currency || '');
      const imageUrl = String(item.imageUrl || item.image || item.image_url || '');
      const shopUrl = String(item.shopUrl || item.shop_url || item.url || '');

      records.push({
        run_id: meta.runId ?? null,
        group: meta.group ?? null,
        style: meta.style ?? null,
        occasion: meta.occasion ?? null,
        comment: meta.comment ?? '',
        request_id: meta.requestId ?? payload?.generationRequestId ?? null,
        created_at: meta.createdAt ?? null,
        outfit_id: outfitId,
        outfit_index: outfitIndex,
        item_index: itemPos,
        direction,
        slot,
        item_id: itemId,
        base_product_id: item.baseProductId ? String(item.baseProductId) : null,
        name,
        brand,
        price,
        currency,
        image_url: imageUrl,
        shop_url: shopUrl,
        engineVersion,
        visualStatus,
        diagnostics,
      });
    }
  }
  return records;
}

function parseArgs(argv) {
  const args = {
    envFile: DEFAULT_ENV_FILE,
    comment: '',
    skipDownload: false,
    rebuildManifest: false,
    requestId: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const flag = argv[i];
    if (flag === '--skip-download') {
      args.skipDownload = true;
      continue;
    }
    if (flag === '--rebuild-manifest') {
      args.rebuildManifest = true;
      continue;
    }
    const next = argv[i + 1];
    if (next === undefined && flag.startsWith('--')) {
      throw new Error(`Missing value for ${flag}`);
    }
    switch (flag) {
      case '--run-id':
        args.runId = next;
        i += 1;
        break;
      case '--group':
        args.group = next;
        i += 1;
        break;
      case '--style':
        args.style = next;
        i += 1;
        break;
      case '--occasion':
        args.occasion = next;
        i += 1;
        break;
      case '--comment':
        args.comment = next;
        i += 1;
        break;
      case '--since':
        args.since = next;
        i += 1;
        break;
      case '--request-id':
        args.requestId = next;
        i += 1;
        break;
      case '--out':
        args.out = next;
        i += 1;
        break;
      case '--env-file':
        args.envFile = next;
        i += 1;
        break;
      default:
        throw new Error(`Unknown argument: ${flag}`);
    }
  }
  if (args.rebuildManifest) {
    if (!args.out) throw new Error('Missing required argument for out');
    return args;
  }
  for (const req of ['runId', 'group', 'style', 'occasion', 'out']) {
    if (!args[req]) {
      throw new Error(`Missing required argument for ${req}`);
    }
  }
  if (!args.since && !args.requestId) {
    throw new Error('Missing required argument: --since or --request-id');
  }
  return args;
}

function readSupabaseSecrets(envFilePath) {
  const raw = fs.readFileSync(envFilePath, 'utf8');
  let supabaseUrl = '';
  let serviceKey = '';
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const eqIdx = trimmed.indexOf('=');
    if (eqIdx === -1) continue;
    const key = trimmed.slice(0, eqIdx).trim();
    let val = trimmed.slice(eqIdx + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1);
    }
    if (key === 'EXPO_PUBLIC_SUPABASE_URL') supabaseUrl = val;
    if (key === 'SUPABASE_SERVICE_KEY') serviceKey = val;
  }
  if (!supabaseUrl || !serviceKey) {
    throw new Error('Missing EXPO_PUBLIC_SUPABASE_URL or SUPABASE_SERVICE_KEY in env file');
  }
  return { supabaseUrl: supabaseUrl.replace(/\/+$/, ''), serviceKey };
}

function loadCapturedIds(filePath) {
  if (!fs.existsSync(filePath)) return [];
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

async function downloadImage(url) {
  let lastErr = null;
  for (let attempt = 1; attempt <= MAX_DOWNLOAD_ATTEMPTS; attempt += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), DOWNLOAD_TIMEOUT_MS);
    try {
      const res = await fetch(url, {
        headers: {
          'User-Agent': 'AIWardrobe-QA/1.0',
          Accept: 'image/jpeg,image/png,image/webp,image/*',
        },
        signal: controller.signal,
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const arrayBuf = await res.arrayBuffer();
      const buffer = Buffer.from(arrayBuf);
      if (buffer.length === 0) {
        throw new Error('Empty image body');
      }
      const contentType = res.headers.get('content-type') || '';
      const ext = detectImageExt(contentType, buffer);
      const sha256 = createHash('sha256').update(buffer).digest('hex');
      return { buffer, ext, sha256, bytes: buffer.length, contentType };
    } catch (err) {
      lastErr = err;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr || new Error('Download failed');
}

function rebuildManifest(archiveDir) {
  const rawDir = path.join(archiveDir, 'raw_responses');
  const runsDir = path.join(archiveDir, 'runs');
  const manifestPath = path.join(archiveDir, 'manifest.jsonl');

  const runsByRequestId = new Map();
  if (fs.existsSync(runsDir)) {
    for (const file of fs.readdirSync(runsDir).filter((f) => f.endsWith('.json')).sort()) {
      const runData = JSON.parse(fs.readFileSync(path.join(runsDir, file), 'utf8'));
      if (runData.request_id) {
        runsByRequestId.set(runData.request_id, { file, data: runData });
      }
    }
  }

  const slotByKey = new Map();
  if (fs.existsSync(rawDir)) {
    for (const file of fs.readdirSync(rawDir).filter((f) => f.endsWith('.json')).sort()) {
      const rawDoc = JSON.parse(fs.readFileSync(path.join(rawDir, file), 'utf8'));
      const reqId = rawDoc.request_id;
      const runEntry = runsByRequestId.get(reqId);
      const runMeta = runEntry?.data || {};
      const extracted = extractItemsFromPayload(rawDoc.response_payload || {}, {
        runId: runMeta.run_id || null,
        group: runMeta.group || null,
        style: runMeta.style || null,
        occasion: runMeta.occasion || null,
        comment: runMeta.comment || '',
        requestId: reqId,
        createdAt: rawDoc.created_at || runMeta.created_at || null,
      });
      for (const it of extracted) {
        slotByKey.set(`${reqId}|${it.outfit_index}|${it.item_index}`, it.slot);
      }
      if (runEntry && Array.isArray(runMeta.items)) {
        runMeta.items = runMeta.items.map((it, idx) => {
          const matched = extracted.find(
            (e) => e.outfit_index === it.outfit_index && e.item_id === it.item_id && (idx >= 0),
          );
          return matched ? { ...it, slot: matched.slot } : it;
        });
        fs.writeFileSync(path.join(runsDir, runEntry.file), JSON.stringify(runMeta, null, 2));
      }
    }
  }

  const lines = fs.existsSync(manifestPath)
    ? fs.readFileSync(manifestPath, 'utf8').split(/\r?\n/).filter(Boolean)
    : [];
  const updated = [];
  let renamedCount = 0;

  for (const line of lines) {
    const rec = JSON.parse(line);
    const key = `${rec.request_id}|${rec.outfit_index}|${rec.item_index}`;
    const newSlot = slotByKey.get(key) || rec.slot;
    rec.slot = newSlot;

    if (rec.local_image_path && newSlot && newSlot !== 'unknown') {
      const oldRel = rec.local_image_path;
      const base = path.basename(oldRel);
      const dirRel = path.dirname(oldRel);
      if (base.includes('_unknown_')) {
        const newBase = base.replace('_unknown_', `_${newSlot}_`);
        const newRel = path.join(dirRel, newBase);
        const oldAbs = path.join(archiveDir, oldRel);
        const newAbs = path.join(archiveDir, newRel);
        if (fs.existsSync(oldAbs)) {
          fs.renameSync(oldAbs, newAbs);
          renamedCount += 1;
        }
        rec.local_image_path = newRel;
        if (rec.saved_image_file) rec.saved_image_file = newRel;
      }
    }
    updated.push(JSON.stringify(rec));
  }

  fs.writeFileSync(manifestPath, updated.length ? `${updated.join('\n')}\n` : '');
  console.log(JSON.stringify({ ok: true, rebuilt_records: updated.length, renamed_files: renamedCount }));
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const archiveDir = path.resolve(args.out);
  if (args.rebuildManifest) {
    rebuildManifest(archiveDir);
    return;
  }

  const { supabaseUrl, serviceKey } = readSupabaseSecrets(args.envFile);

  const rawDir = path.join(archiveDir, 'raw_responses');
  const runsDir = path.join(archiveDir, 'runs');
  const runImagesDir = path.join(
    archiveDir,
    'clothing_images',
    'by_run',
    `${args.runId}_${safeSlug(args.style, 24)}_${safeSlug(args.occasion, 24)}`,
  );
  const capturedIdsPath = path.join(archiveDir, 'captured_request_ids.json');
  const manifestPath = path.join(archiveDir, 'manifest.jsonl');

  fs.mkdirSync(rawDir, { recursive: true });
  fs.mkdirSync(runsDir, { recursive: true });
  fs.mkdirSync(runImagesDir, { recursive: true });

  const queryUrl = args.requestId
    ? `${supabaseUrl}/rest/v1/stylist6_completed_results?select=request_id,created_at,response_payload&request_id=eq.${encodeURIComponent(args.requestId)}&limit=1`
    : `${supabaseUrl}/rest/v1/stylist6_completed_results` +
      `?select=request_id,created_at,response_payload` +
      `&created_at=gte.${encodeURIComponent(args.since)}` +
      `&order=created_at.desc&limit=5`;

  const res = await fetch(queryUrl, {
    headers: {
      apikey: serviceKey,
      Authorization: `Bearer ${serviceKey}`,
      Accept: 'application/json',
    },
  });
  if (!res.ok) {
    throw new Error(`Supabase query failed with HTTP ${res.status}`);
  }
  const rows = await res.json();
  if (!Array.isArray(rows) || rows.length === 0) {
    throw new Error(`No stylist6_completed_results rows found since ${args.since}`);
  }

  const capturedIds = loadCapturedIds(capturedIdsPath);
  const capturedSet = new Set(capturedIds);
  const row = rows.find((r) => r && r.request_id && !capturedSet.has(r.request_id));
  if (!row) {
    throw new Error(`All ${rows.length} recent rows since ${args.since} were already captured`);
  }

  const requestId = String(row.request_id);
  const sanitized = sanitizePayload(row.response_payload || {});
  const rawFilename = `${args.runId}_${safeSlug(requestId, 64)}.json`;
  const rawPath = path.join(rawDir, rawFilename);
  fs.writeFileSync(
    rawPath,
    JSON.stringify({ request_id: requestId, created_at: row.created_at, response_payload: sanitized }, null, 2),
  );

  const items = extractItemsFromPayload(sanitized, {
    runId: args.runId,
    group: args.group,
    style: args.style,
    occasion: args.occasion,
    comment: args.comment,
    requestId,
    createdAt: row.created_at,
  });

  const manifestLines = [];
  let downloadSuccessCount = 0;
  let downloadErrorCount = 0;

  for (const rec of items) {
    const shortId = safeSlug(rec.item_id || 'noid', 12);
    const titleSlug = safeSlug(rec.name || rec.brand || rec.slot, 32);
    let imagePath = null;
    let imageSha256 = null;
    let imageBytes = 0;
    let downloadError = null;

    if (!args.skipDownload && rec.image_url) {
      try {
        const dl = await downloadImage(rec.image_url);
        const fileName = `look${rec.outfit_index + 1}_${rec.slot}_${titleSlug}_${shortId}.${dl.ext}`;
        const fullImgPath = path.join(runImagesDir, fileName);
        fs.writeFileSync(fullImgPath, dl.buffer);
        imagePath = path.relative(archiveDir, fullImgPath);
        imageSha256 = dl.sha256;
        imageBytes = dl.bytes;
        downloadSuccessCount += 1;
      } catch (err) {
        downloadError = String(err?.message || err);
        downloadErrorCount += 1;
      }
    }

    const enriched = {
      ...rec,
      local_image_path: imagePath,
      image_sha256: imageSha256,
      image_bytes: imageBytes,
      download_error: downloadError,
    };
    manifestLines.push(JSON.stringify(enriched));
  }

  if (manifestLines.length > 0) {
    fs.appendFileSync(manifestPath, `${manifestLines.join('\n')}\n`);
  }

  const runSummary = {
    run_id: args.runId,
    group: args.group,
    style: args.style,
    occasion: args.occasion,
    comment: args.comment,
    since: args.since,
    request_id: requestId,
    created_at: row.created_at,
    raw_response_path: path.relative(archiveDir, rawPath),
    outfit_count: Array.isArray(sanitized?.outfits) ? sanitized.outfits.length : 0,
    item_count: items.length,
    downloaded_count: downloadSuccessCount,
    download_error_count: downloadErrorCount,
    engineVersion: sanitized?.engineVersion ?? sanitized?.engine ?? null,
    visualStatus: sanitized?.visualStatus ?? sanitized?.diagnostics?.visualAtelierStatus ?? null,
    diagnostics: extractDiagnostics(sanitized),
    items: items.map((it) => ({
      outfit_index: it.outfit_index,
      slot: it.slot,
      item_id: it.item_id,
      name: it.name,
      brand: it.brand,
      image_url: it.image_url,
    })),
  };

  fs.writeFileSync(path.join(runsDir, `${args.runId}.json`), JSON.stringify(runSummary, null, 2));

  capturedIds.push(requestId);
  fs.writeFileSync(capturedIdsPath, JSON.stringify(capturedIds, null, 2));

  console.log(
    JSON.stringify({
      ok: true,
      run_id: args.runId,
      request_id: requestId,
      outfits: runSummary.outfit_count,
      items: runSummary.item_count,
      downloaded: downloadSuccessCount,
      download_errors: downloadErrorCount,
    }),
  );
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(fs.realpathSync(process.argv[1])).href;
if (isMain) {
  main().catch((err) => {
    console.error(`[fetch_completed_result] ERROR: ${err?.message || err}`);
    process.exit(1);
  });
}
