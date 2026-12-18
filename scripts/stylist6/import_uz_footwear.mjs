#!/usr/bin/env node
/**
 * Import verified Uzbekistan men's footwear (Zara Uzbekistan & Massimo Dutti
 * Uzbekistan) into public.shop_catalog, reactivate visually-verified unique
 * zara-uz-white-bg / massimo-uz-white-bg shoe rows, and populate missing
 * catalog_garment_intelligence (version=1, slot='shoes').
 *
 * Defaults to --dry-run. Pass --apply to write to Supabase.
 * Run: node scripts/stylist6/import_uz_footwear.mjs [--input path.json] [--reactivate-whitebg] [--apply]
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fashionIntelligence, FASHION_INTELLIGENCE_VERSION } from '../../src/domain/garmentDescriptor.ts';
import { hashCatalogEvidence, manufacturerUrlSubtype, searchVector } from './enrich_imported_footwear.mjs';

const require = createRequire(import.meta.url);
const envPath = fs.existsSync('.env') ? '.env' : '/Users/v.zahid/AIWardrobe/.env';
require('dotenv').config({ path: envPath, quiet: true });
const { createClient } = require('@supabase/supabase-js');

export const ZARA_SOURCE = 'zara-uz-shoes-20261218-product-only';
export const MASSIMO_SOURCE = 'massimo-uz-shoes-20261218-product-only';
export const FRGROUP_SOURCE = 'frgroup-uz-shoes-20261218-product-only';
export const MIN_IMAGE_BYTES = 5120;

const ALLOWED_IMAGE_HOSTS = new Set([
  'static.zara.net',
  'static.massimodutti.net',
  'media.frgroup.uz',
  'pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev',
]);

const EXCLUDE_NON_FOOTWEAR_RE = /\b(shoe\s*care|shoe\s*tree|shoe\s*horn|creme|cream|polish|wax|brush|lace|laces|insole|insoles|sock|socks|belt|belts|bag|bags|backpack|handbag|wallet|cardholder|perfume|cologne|gift\s*card|women'?s?|woman|ladies|female)\b/i;

export function brandNameKey(brand, name) {
  return `${String(brand || '').trim().toLowerCase()}|||${String(name || '').trim().toLowerCase()}`;
}

export function isValidUzImageUrl(url) {
  try {
    const u = new URL(String(url || ''));
    return u.protocol === 'https:' && ALLOWED_IMAGE_HOSTS.has(u.hostname.toLowerCase());
  } catch {
    return false;
  }
}

export function isValidUzPdpUrl(url, brand) {
  try {
    const u = new URL(String(url || ''));
    if (u.protocol !== 'https:') return false;
    const host = u.hostname.toLowerCase();
    if (brand === 'Zara') return (host === 'www.zara.com' || host === 'zara.com') && u.pathname.startsWith('/uz/');
    if (brand === 'Massimo Dutti') return (host === 'www.massimodutti.com' || host === 'massimodutti.com') && u.pathname.startsWith('/uz/');
    if (brand === 'Tommy Hilfiger' || brand === 'Calvin Klein') return host === 'frgroup.uz';
    return false;
  } catch {
    return false;
  }
}

export function normalizeUzShoeItem(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const brand = String(raw.brand || '').trim();
  const name = String(raw.name || '').trim();
  const price = Number(raw.price);
  const currency = String(raw.currency || 'UZS').trim().toUpperCase();
  const sourceUrl = String(raw.source_url || raw.url || '').trim();
  const imageUrl = String(raw.image_url || raw.image || '').trim();

  if (!brand || !name || EXCLUDE_NON_FOOTWEAR_RE.test(name)) return null;
  if (currency !== 'UZS' || !Number.isFinite(price) || price <= 0 || price >= 100_000_000) return null;
  if (!isValidUzPdpUrl(sourceUrl, brand) || !isValidUzImageUrl(imageUrl)) return null;

  const source = brand === 'Zara'
    ? ZARA_SOURCE
    : brand === 'Massimo Dutti'
      ? MASSIMO_SOURCE
      : FRGROUP_SOURCE;
  const prefix = brand === 'Zara' ? 'zara-uz' : brand === 'Massimo Dutti' ? 'md-uz' : 'fr-uz';
  const id = String(raw.id || `${prefix}-${crypto.createHash('sha256').update(`${brand}:${sourceUrl}:${imageUrl}`).digest('hex').slice(0, 14)}`);

  return {
    id,
    brand,
    name,
    price,
    currency: 'UZS',
    category: 'shoes',
    garment_type: 'shoes',
    gender: 'menswear',
    description: raw.description || `${brand} Uzbekistan men's footwear · official product-only photo on clean background`,
    image_url: imageUrl,
    is_active: true,
    source,
    source_url: sourceUrl,
    external_id: raw.external_id ? String(raw.external_id) : null,
  };
}

export async function verifyImageUrl(url, fetchImpl = fetch) {
  if (!isValidUzImageUrl(url)) return { ok: false, reason: 'disallowed_host' };
  try {
    const res = await fetchImpl(url, {
      method: 'GET',
      headers: { 'User-Agent': 'Mozilla/5.0' },
      signal: AbortSignal.timeout(10000),
    });
    if (res.status !== 200) return { ok: false, reason: `http_${res.status}` };
    const ct = String(res.headers.get('content-type') || '').toLowerCase();
    if (!ct.startsWith('image/')) return { ok: false, reason: `bad_content_type_${ct}` };
    const buf = await res.arrayBuffer();
    if (buf.byteLength <= MIN_IMAGE_BYTES) return { ok: false, reason: `too_small_${buf.byteLength}` };
    return { ok: true, bytes: buf.byteLength, contentType: ct };
  } catch (err) {
    return { ok: false, reason: err?.message || 'fetch_error' };
  }
}

export function planUniqueShoeAdditions({ candidates, existingActiveRows }) {
  const usedImages = new Set();
  const usedBrandNames = new Set();
  for (const r of existingActiveRows || []) {
    if (r.image_url) usedImages.add(String(r.image_url).trim());
    if (r.garment_type === 'shoes' || r.category === 'shoes') {
      usedBrandNames.add(brandNameKey(r.brand, r.name));
    }
  }

  const selected = [];
  const skipped = [];
  for (const c of candidates || []) {
    const img = String(c.image_url || '').trim();
    const bn = brandNameKey(c.brand, c.name);
    if (!img || usedImages.has(img) || usedBrandNames.has(bn)) {
      skipped.push({ id: c.id, name: c.name, reason: 'duplicate' });
      continue;
    }
    usedImages.add(img);
    usedBrandNames.add(bn);
    selected.push(c);
  }
  return { selected, skipped };
}

export function buildShoeIntelligenceRow(row) {
  if (!row || !row.id || !row.is_active) throw new Error('invalid_active_shoe_row');
  const evidence = { ...row, macroCategory: 'shoes', type: 'shoes', isShopItem: true };
  let intelligence = fashionIntelligence(evidence);
  const manufacturerType = intelligence.descriptor.subtype === 'unknown' ? manufacturerUrlSubtype(row) : null;
  if (manufacturerType) {
    const adjusted = fashionIntelligence({
      ...evidence,
      description: `${row.description || ''} Manufacturer product type: ${manufacturerType}.`,
    });
    intelligence = {
      ...adjusted,
      descriptor: {
        ...adjusted.descriptor,
        evidence: [...adjusted.descriptor.evidence, `source:manufacturer-product-url:${manufacturerType}`],
      },
    };
  }
  return {
    product_id: row.id,
    version: FASHION_INTELLIGENCE_VERSION,
    source_hash: hashCatalogEvidence(row),
    slot: 'shoes',
    subtype: intelligence.descriptor.subtype,
    formality: intelligence.descriptor.formality,
    search_document: searchVector(manufacturerType ? { ...row, description: `${row.description || ''} ${manufacturerType}` } : row),
    intelligence,
  };
}

async function verifyBatchConcurrently(items, concurrency = 10, fetchImpl = fetch) {
  const verified = [];
  const rejected = [];
  let idx = 0;
  async function worker() {
    while (idx < items.length) {
      const cur = items[idx++];
      const check = await verifyImageUrl(cur.image_url, fetchImpl);
      if (check.ok) verified.push(cur);
      else rejected.push({ id: cur.id, name: cur.name, reason: check.reason });
    }
  }
  await Promise.all(Array.from({ length: concurrency }, () => worker()));
  return { verified, rejected };
}

async function main() {
  const apply = process.argv.includes('--apply');
  const reactivateWhiteBg = process.argv.includes('--reactivate-whitebg');
  const inputIdx = process.argv.indexOf('--input');
  const inputPath = inputIdx !== -1 ? process.argv[inputIdx + 1] : null;

  const url = process.env.EXPO_PUBLIC_SUPABASE_URL;
  const key = process.env.SUPABASE_SERVICE_KEY;
  if (!url || !key) throw new Error('missing_supabase_credentials');
  const sb = createClient(url, key, { auth: { persistSession: false, autoRefreshToken: false } });

  const existingActive = [];
  for (let from = 0; ; from += 1000) {
    const { data, error } = await sb
      .from('shop_catalog')
      .select('id,name,brand,garment_type,category,image_url,source,is_active')
      .eq('is_active', true)
      .order('id')
      .range(from, from + 999);
    if (error) throw error;
    existingActive.push(...data);
    if (data.length < 1000) break;
  }

  let toUpsert = [];
  let rejectedNew = [];
  if (inputPath && fs.existsSync(inputPath)) {
    const parsed = JSON.parse(fs.readFileSync(inputPath, 'utf8'));
    const rawItems = Array.isArray(parsed)
      ? parsed
      : Object.values(parsed || {}).flatMap((v) => (Array.isArray(v) ? v : []));
    const normalized = rawItems.map(normalizeUzShoeItem).filter(Boolean);
    const { selected } = planUniqueShoeAdditions({ candidates: normalized, existingActiveRows: existingActive });
    const res = await verifyBatchConcurrently(selected);
    toUpsert = res.verified;
    rejectedNew = res.rejected;
  }

  let reactivateIds = [];
  if (reactivateWhiteBg) {
    const { data: inactiveWhiteBg, error: wbErr } = await sb
      .from('shop_catalog')
      .select('id,name,brand,price,currency,category,garment_type,source,source_url,image_url,is_active')
      .in('source', ['zara-uz-white-bg', 'massimo-uz-white-bg'])
      .eq('is_active', false)
      .eq('garment_type', 'shoes');
    if (wbErr) throw wbErr;

    const validWhiteBg = (inactiveWhiteBg || []).filter(
      (r) => r.currency === 'UZS' && Number(r.price) > 0 && isValidUzPdpUrl(r.source_url, r.brand) && isValidUzImageUrl(r.image_url)
    );
    const { selected } = planUniqueShoeAdditions({
      candidates: validWhiteBg,
      existingActiveRows: [...existingActive, ...toUpsert],
    });
    const { verified } = await verifyBatchConcurrently(selected);
    reactivateIds = verified.map((r) => r.id);
  }

  console.log(JSON.stringify({
    mode: apply ? 'apply' : 'dry-run',
    newItemsToUpsert: toUpsert.length,
    rejectedNewImages: rejectedNew.length,
    reactivateWhiteBgIds: reactivateIds.length,
  }, null, 2));

  if (!apply) return;

  for (let i = 0; i < toUpsert.length; i += 50) {
    const batch = toUpsert.slice(i, i + 50);
    const { error } = await sb.from('shop_catalog').upsert(batch, { onConflict: 'id' });
    if (error) throw new Error(`upsert_${i}:${error.message}`);
  }

  if (reactivateIds.length > 0) {
    const { error } = await sb.from('shop_catalog').update({ is_active: true }).in('id', reactivateIds);
    if (error) throw new Error(`reactivate_whitebg:${error.message}`);
  }

  // Populate catalog_garment_intelligence (version=1, slot='shoes') for ALL active shoes lacking v1
  const activeShoes = [];
  for (let from = 0; ; from += 500) {
    const { data, error } = await sb
      .from('shop_catalog')
      .select('id,name,description,brand,category,garment_type,image_url,source_url,source,is_active')
      .eq('is_active', true)
      .eq('garment_type', 'shoes')
      .order('id')
      .range(from, from + 499);
    if (error) throw error;
    activeShoes.push(...data);
    if (data.length < 500) break;
  }

  const hasIntel = new Set();
  for (let i = 0; i < activeShoes.length; i += 500) {
    const chunk = activeShoes.slice(i, i + 500).map((r) => r.id);
    const { data, error } = await sb
      .from('catalog_garment_intelligence')
      .select('product_id')
      .eq('version', 1)
      .in('product_id', chunk);
    if (error) throw error;
    for (const r of data || []) hasIntel.add(r.product_id);
  }

  const missing = activeShoes.filter((r) => !hasIntel.has(r.id));
  const intelRows = missing.map(buildShoeIntelligenceRow);
  for (let i = 0; i < intelRows.length; i += 100) {
    const batch = intelRows.slice(i, i + 100);
    const { error } = await sb.from('catalog_garment_intelligence').upsert(batch, { onConflict: 'product_id' });
    if (error) throw new Error(`intel_upsert_${i}:${error.message}`);
  }

  console.log(JSON.stringify({
    applied: true,
    upsertedShoes: toUpsert.length,
    reactivatedWhiteBgShoes: reactivateIds.length,
    populatedIntelligenceRows: intelRows.length,
  }, null, 2));
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname)) {
  main().catch((err) => {
    console.error(err);
    process.exitCode = 1;
  });
}
