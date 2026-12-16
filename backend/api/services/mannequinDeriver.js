/**
 * Photo-to-Mannequin Specification Deriver (R1)
 *
 * Pure ESM + sharp + typed-array CV pipeline.
 * Zero top-level supabase.js import (safe for standalone tests, CLI, and root Jest).
 *
 * Pipeline:
 *   1. SSRF-safe input loading (Buffer / data URI / HTTPS / optional local file in test mode)
 *   2. EXIF auto-rotation + bounded resize (max 256x340 analysis grid)
 *   3. Multi-cluster border Lab background modeling + Sobel edge-guided floodfill
 *      + interior arm-gap/leg-gap separation + connected-component cleanup
 *   4. Anatomical scanline landmarking (with inner-torso vs outer-arm separation)
 *      + framing detection (full_body / three_quarter_body / upper_body)
 *   5. Skin-tone & lighting extraction in YCbCr chromaticity space
 *   6. Optional VLM semantic fusion (bounded 3,000ms timeout, graceful fallback)
 *   7. LRU derivation cache keyed by sourcePhotoSha256 + options
 */

import sharp from 'sharp';
import crypto from 'node:crypto';
import dns from 'node:dns/promises';
import net from 'node:net';
import fs from 'node:fs/promises';
import path from 'node:path';

const MAX_IMAGE_BYTES = 10 * 1024 * 1024; // 10 MB
const MAX_INPUT_PIXELS = 16_000_000;
const FETCH_TIMEOUT_MS = 8000;
const MAX_REDIRECTS = 2;
const VLM_TIMEOUT_MS = 3000;
const DERIVATION_CACHE_MAX = 64;

const CANVAS_WIDTH = 768;
const CANVAS_HEIGHT = 1024;

// LRU cache: Map preserves insertion order; delete+set refreshes recency.
const derivationCache = new Map();

// Precomputed sRGB -> linear LUT for Lab conversion
const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function round4(val) {
  return Math.round(val * 10000) / 10000;
}

function round1(val) {
  return Math.round(val * 10) / 10;
}

function createCodedError(message, statusCode = 422, code = 'invalid_photo') {
  const err = new Error(message);
  err.statusCode = statusCode;
  err.code = code;
  return err;
}

// ─── SSRF & Safe Image Loader ────────────────────────────────────────────────

function ipv4ToInt(ip) {
  const parts = ip.split('.').map(Number);
  if (parts.length !== 4 || parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) {
    return null;
  }
  return (((parts[0] << 24) >>> 0) + (parts[1] << 16) + (parts[2] << 8) + parts[3]) >>> 0;
}

function isBlockedIpv4Int(num) {
  if (num === null) return true;
  const b0 = (num >>> 24) & 0xff;
  const b1 = (num >>> 16) & 0xff;
  const b2 = (num >>> 8) & 0xff;
  if (b0 === 0) return true; // 0.0.0.0/8
  if (b0 === 10) return true; // 10.0.0.0/8 RFC1918
  if (b0 === 100 && b1 >= 64 && b1 <= 127) return true; // 100.64.0.0/10 CGNAT
  if (b0 === 127) return true; // 127.0.0.0/8 loopback
  if (b0 === 169 && b1 === 254) return true; // 169.254.0.0/16 link-local / cloud metadata
  if (b0 === 172 && b1 >= 16 && b1 <= 31) return true; // 172.16.0.0/12 RFC1918
  if (b0 === 192 && b1 === 0 && (b2 === 0 || b2 === 2)) return true; // 192.0.0.0/24, TEST-NET-1
  if (b0 === 192 && b1 === 168) return true; // 192.168.0.0/16 RFC1918
  if (b0 === 198 && (b1 === 18 || b1 === 19)) return true; // 198.18.0.0/15 benchmark
  if (b0 === 198 && b1 === 51 && b2 === 100) return true; // TEST-NET-2
  if (b0 === 203 && b1 === 0 && b2 === 113) return true; // TEST-NET-3
  if (b0 >= 224) return true; // multicast + reserved
  return false;
}

function expandIpv6ToWords(ip) {
  let clean = ip;
  // Handle optional embedded IPv4 tail (e.g. ::ffff:127.0.0.1 or 0:0:0:0:0:ffff:127.0.0.1)
  const lastColon = clean.lastIndexOf(':');
  let embeddedIpv4Words = null;
  if (lastColon !== -1 && clean.slice(lastColon + 1).includes('.')) {
    const ipv4Int = ipv4ToInt(clean.slice(lastColon + 1));
    if (ipv4Int === null) return null;
    embeddedIpv4Words = [(ipv4Int >>> 16) & 0xffff, ipv4Int & 0xffff];
    clean = clean.slice(0, lastColon);
    if (!clean.includes(':')) clean = `${clean}:`;
  }

  const targetWords = embeddedIpv4Words ? 6 : 8;
  const halves = clean.split('::');
  if (halves.length > 2) return null;

  const parseGroups = (s) => {
    if (!s) return [];
    const parts = s.split(':');
    const out = [];
    for (const p of parts) {
      if (!/^[0-9a-f]{1,4}$/i.test(p)) return null;
      out.push(parseInt(p, 16));
    }
    return out;
  };

  let words;
  if (halves.length === 1) {
    words = parseGroups(halves[0]);
    if (!words || words.length !== targetWords) return null;
  } else {
    const left = parseGroups(halves[0]);
    const right = parseGroups(halves[1]);
    if (!left || !right) return null;
    const missing = targetWords - (left.length + right.length);
    if (missing < 1) return null;
    words = [...left, ...new Array(missing).fill(0), ...right];
  }

  return embeddedIpv4Words ? [...words, ...embeddedIpv4Words] : words;
}

export function isPrivateOrReservedIp(rawIp) {
  if (!rawIp || typeof rawIp !== 'string') return true;
  let ip = rawIp.trim().toLowerCase();
  if (ip.startsWith('[') && ip.endsWith(']')) {
    ip = ip.slice(1, -1);
  }
  const zoneIdx = ip.indexOf('%');
  if (zoneIdx !== -1) ip = ip.slice(0, zoneIdx);

  const family = net.isIP(ip);
  if (family === 4) {
    return isBlockedIpv4Int(ipv4ToInt(ip));
  }
  if (family === 6) {
    const w = expandIpv6ToWords(ip);
    if (!w) return true;
    const allZero = w.every((x) => x === 0);
    if (allZero) return true; // :: unspecified
    if (w.slice(0, 7).every((x) => x === 0) && w[7] === 1) return true; // ::1 loopback

    // IPv4-mapped ::ffff:0:0/96
    if (w.slice(0, 5).every((x) => x === 0) && w[5] === 0xffff) {
      return isBlockedIpv4Int(((w[6] << 16) | w[7]) >>> 0);
    }
    // IPv4-translated ::ffff:0:0:0/96
    if (w.slice(0, 4).every((x) => x === 0) && w[4] === 0xffff && w[5] === 0) {
      return isBlockedIpv4Int(((w[6] << 16) | w[7]) >>> 0);
    }
    // IPv4-compatible ::/96
    if (w.slice(0, 6).every((x) => x === 0)) {
      return isBlockedIpv4Int(((w[6] << 16) | w[7]) >>> 0);
    }
    // NAT64 64:ff9b::/96
    if (w[0] === 0x0064 && w[1] === 0xff9b && w.slice(2, 6).every((x) => x === 0)) {
      return isBlockedIpv4Int(((w[6] << 16) | w[7]) >>> 0);
    }
    // NAT64 Local-Use 64:ff9b:1::/48 (RFC 8215)
    if (w[0] === 0x0064 && w[1] === 0xff9b && w[2] === 0x0001) {
      return true;
    }
    // 6to4 2002::/16 (RFC 3056) — embedded IPv4 in w[1..2]
    if (w[0] === 0x2002) {
      return isBlockedIpv4Int(((w[1] << 16) | w[2]) >>> 0);
    }
    if ((w[0] & 0xfe00) === 0xfc00) return true; // fc00::/7 ULA
    if ((w[0] & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
    if ((w[0] & 0xff00) === 0xff00) return true; // ff00::/8 multicast
    if (w[0] === 0x0100 && w[1] === 0 && w[2] === 0 && w[3] === 0) return true; // 100::/64 discard
    return false;
  }
  return true;
}

export async function validateRemoteImageUrl(rawUrl, options = {}) {
  const dnsLookup = options.dnsLookup || ((hostname) => dns.lookup(hostname, { all: true }));
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw createCodedError('Invalid image URL', 422, 'unsafe_image_uri');
  }

  if (parsed.protocol !== 'https:') {
    throw createCodedError('Only https:// image URLs are allowed', 422, 'unsafe_image_uri');
  }
  if (parsed.username || parsed.password) {
    throw createCodedError('Credentials in image URL are not allowed', 422, 'unsafe_image_uri');
  }

  const host = parsed.hostname.toLowerCase().replace(/\.+$/, '');
  if (
    !host ||
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host.endsWith('.internal') ||
    host.endsWith('.arpa')
  ) {
    throw createCodedError('Blocked internal hostname', 422, 'ssrf_blocked');
  }

  const strippedHost = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  if (net.isIP(strippedHost)) {
    if (isPrivateOrReservedIp(strippedHost)) {
      throw createCodedError('Blocked private or reserved IP address', 422, 'ssrf_blocked');
    }
    return parsed;
  }

  let records;
  try {
    records = await dnsLookup(strippedHost);
  } catch {
    throw createCodedError('Unable to resolve image host', 502, 'remote_fetch_failed');
  }

  if (!Array.isArray(records) || records.length === 0) {
    throw createCodedError('No DNS records for image host', 502, 'remote_fetch_failed');
  }

  for (const rec of records) {
    const addr = typeof rec === 'string' ? rec : rec?.address;
    if (isPrivateOrReservedIp(addr)) {
      throw createCodedError('Resolved IP is private or reserved', 422, 'ssrf_blocked');
    }
  }

  return parsed;
}

async function readStreamWithLimit(body, maxBytes) {
  if (!body) throw createCodedError('Empty image response body', 502, 'remote_fetch_failed');
  if (typeof body.getReader === 'function') {
    const reader = body.getReader();
    const chunks = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        total += value.byteLength;
        if (total > maxBytes) {
          await reader.cancel().catch(() => {});
          throw createCodedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
        }
        chunks.push(Buffer.from(value));
      }
    }
    return Buffer.concat(chunks, total);
  }
  // Fallback for Node streams or mock Response.arrayBuffer()
  const ab = await body.arrayBuffer();
  if (ab.byteLength > maxBytes) {
    throw createCodedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
  }
  return Buffer.from(ab);
}

export async function loadSafeImageBuffer(input, options = {}) {
  const {
    allowLocalFiles = false,
    allowRawBase64 = false,
    fetchImpl = globalThis.fetch,
    dnsLookup,
    maxBytes = MAX_IMAGE_BYTES,
    timeoutMs = FETCH_TIMEOUT_MS,
  } = options;

  if (Buffer.isBuffer(input)) {
    if (input.length === 0) throw createCodedError('Image buffer is empty', 422, 'invalid_photo');
    if (input.length > maxBytes) throw createCodedError('Image exceeds 10MB limit', 422, 'image_too_large');
    return input;
  }

  if (typeof input !== 'string' || !input.trim()) {
    throw createCodedError('Image input must be a non-empty string or Buffer', 400, 'invalid_input');
  }

  const trimmed = input.trim();

  // 1. Data URI
  if (trimmed.startsWith('data:')) {
    const match = /^data:(image\/(?:png|jpeg|jpg|webp|gif|heic|heif));base64,([A-Za-z0-9+/=\s]+)$/i.exec(trimmed);
    if (!match) {
      throw createCodedError('Unsupported or malformed image data URI', 422, 'unsafe_image_uri');
    }
    const cleanB64 = match[2].replace(/\s+/g, '');
    const buf = Buffer.from(cleanB64, 'base64');
    if (buf.length === 0) throw createCodedError('Empty base64 image', 422, 'invalid_photo');
    if (buf.length > maxBytes) throw createCodedError('Image exceeds 10MB limit', 422, 'image_too_large');
    return buf;
  }

  // 2. HTTPS URL (with manual redirect validation)
  if (/^https?:\/\//i.test(trimmed)) {
    let currentUrl = trimmed;
    for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
      await validateRemoteImageUrl(currentUrl, { dnsLookup });
      if (typeof fetchImpl !== 'function') {
        throw createCodedError('Fetch implementation unavailable', 502, 'remote_fetch_failed');
      }

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      let resp;
      try {
        resp = await fetchImpl(currentUrl, {
          method: 'GET',
          redirect: 'manual',
          signal: controller.signal,
          headers: { Accept: 'image/png,image/jpeg,image/webp,image/*;q=0.8' },
        });
      } catch (err) {
        clearTimeout(timer);
        if (err?.name === 'AbortError') {
          throw createCodedError('Remote image fetch timed out', 502, 'remote_fetch_timeout');
        }
        throw createCodedError(`Remote image fetch failed: ${err?.message || 'network error'}`, 502, 'remote_fetch_failed');
      }
      clearTimeout(timer);

      if (resp.status >= 300 && resp.status < 400) {
        const loc = resp.headers?.get?.('location');
        if (!loc || hop === MAX_REDIRECTS) {
          throw createCodedError('Too many or invalid redirects on image fetch', 502, 'remote_fetch_failed');
        }
        currentUrl = new URL(loc, currentUrl).toString();
        continue;
      }

      if (!resp.ok) {
        throw createCodedError(`Remote image returned HTTP ${resp.status}`, 502, 'remote_fetch_failed');
      }

      const contentLengthHeader = resp.headers?.get?.('content-length');
      if (contentLengthHeader) {
        const cl = Number(contentLengthHeader);
        if (Number.isFinite(cl) && cl > maxBytes) {
          throw createCodedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
        }
      }

      const buf = resp.body
        ? await readStreamWithLimit(resp.body, maxBytes)
        : Buffer.from(await resp.arrayBuffer());
      if (buf.length === 0) throw createCodedError('Empty remote image', 422, 'invalid_photo');
      if (buf.length > maxBytes) throw createCodedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
      return buf;
    }
  }

  // 3. Reject other URL schemes explicitly (file://, ftp://, etc.)
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) {
    throw createCodedError('Unsupported URI scheme for image', 422, 'unsafe_image_uri');
  }

  // 4. Explicit local file path (ONLY when allowLocalFiles === true)
  if (allowLocalFiles) {
    const looksLikePath =
      trimmed.startsWith('/') ||
      trimmed.startsWith('./') ||
      trimmed.startsWith('../') ||
      /\.(png|jpe?g|webp|gif|heic)$/i.test(trimmed);
    if (looksLikePath) {
      const resolved = path.resolve(trimmed);
      const stat = await fs.stat(resolved).catch(() => null);
      if (!stat || !stat.isFile()) {
        throw createCodedError(`Local image file not found: ${trimmed}`, 422, 'invalid_photo');
      }
      if (stat.size > maxBytes) {
        throw createCodedError('Local image exceeds 10MB limit', 422, 'image_too_large');
      }
      return await fs.readFile(resolved);
    }
  }

  // 5. Raw base64 string (only when allowRawBase64 is enabled, e.g. photoBase64 / human_image)
  if (allowRawBase64 && /^[A-Za-z0-9+/=\s]{16,}$/.test(trimmed)) {
    const cleanB64 = trimmed.replace(/\s+/g, '');
    const buf = Buffer.from(cleanB64, 'base64');
    if (buf.length > 0 && buf.length <= maxBytes) {
      return buf;
    }
  }

  throw createCodedError('Unsafe or unsupported image URI', 422, 'unsafe_image_uri');
}

// ─── Color & Lab Conversion Helpers ──────────────────────────────────────────

function rgbToLab(r, g, b) {
  const rl = SRGB_TO_LINEAR[r];
  const gl = SRGB_TO_LINEAR[g];
  const bl = SRGB_TO_LINEAR[b];

  const x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047;
  const y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750;
  const z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883;

  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function rgbToYCbCr(r, g, b) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return [y, cb, cr];
}

function isSkinPixelYCbCr(r, g, b) {
  const [y, cb, cr] = rgbToYCbCr(r, g, b);
  // Reject bright saturated yellow/green stage backgrounds (r > 180, g > 170, b < 110, r-b > 95)
  if (r > 180 && g > 170 && b < 110 && r - b > 95) return false;
  // Reject near-neutral white/cream/grey screens and walls when scanning full image for face anchors
  if (y > 165 && (r - b < 18 || cr < 136)) return false;
  // Support dark skin tones in low-key lighting (r >= 35, y >= 24) through fair skin tones
  return (
    y >= 24 &&
    r >= 35 &&
    cb >= 74 &&
    cb <= 130 &&
    cr >= 132 &&
    cr <= 178 &&
    r >= g * 0.96 &&
    r > b &&
    r <= g * 2.15
  );
}

/**
 * Porcelain-inclusive facial skin chroma gate used inside an already-isolated foreground face ROI.
 * Preserves very fair / overcast / luminous skin tones (Y up to ~240, Cr >= 132.5) while still
 * rejecting achromatic white/grey highlights and yellow/green backdrops.
 */
function isFacialSkinPixelYCbCr(r, g, b) {
  const [y, cb, cr] = rgbToYCbCr(r, g, b);
  if (r > 180 && g > 170 && b < 110 && r - b > 95) return false;
  if (g > r * 1.04 && b < g * 0.78) return false;
  if (y > 196 && (cr < 132.5 || (r - b < 10 && r - g < 5))) return false;
  return (
    y >= 24 &&
    r >= 32 &&
    cb >= 74 &&
    cb <= 130 &&
    cr >= 132 &&
    cr <= 178 &&
    r >= g * 0.98 &&
    r > b &&
    r <= g * 2.10
  );
}

function rgbToHex(r, g, b) {
  const toHex = (n) => clamp(Math.round(n), 0, 255).toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`.toUpperCase();
}

function adjustHexBrightness(r, g, b, delta) {
  return rgbToHex(r + delta, g + delta, b + delta);
}

function deriveSkinShadePalette(r, g, b) {
  // Proportional shading preserves natural warmth on both porcelain fair and deep rich skin tones
  const luma = 0.299 * r + 0.587 * g + 0.114 * b;
  const shadowScale = luma > 175 ? 0.84 : luma > 100 ? 0.80 : 0.74;
  const highlightLift = luma > 210 ? 14 : luma > 130 ? 22 : 26;
  const skinShadowHex = rgbToHex(r * shadowScale, g * (shadowScale * 0.98), b * (shadowScale * 0.97));
  const skinHighlightHex = rgbToHex(
    Math.min(252, r + highlightLift),
    Math.min(248, g + highlightLift * 0.92),
    Math.min(244, b + highlightLift * 0.88)
  );
  return {
    skinToneHex: rgbToHex(r, g, b),
    skinShadowHex,
    skinHighlightHex,
  };
}

// ─── Foreground Person Segmentation (Pure Node Typed-Arrays) ─────────────────

function buildBorderClusters(rgba, W, H, labData) {
  const samples = [];
  const topBand = Math.max(2, Math.floor(H * 0.06));
  const sideBand = Math.max(2, Math.floor(W * 0.06));
  const sideMaxY = Math.floor(H * 0.85);

  for (let y = 0; y < topBand; y++) {
    for (let x = 0; x < W; x += 2) {
      const idx = (y * W + x) * 3;
      samples.push([labData[idx], labData[idx + 1], labData[idx + 2]]);
    }
  }
  for (let y = topBand; y < sideMaxY; y += 2) {
    for (let x = 0; x < sideBand; x++) {
      const idxL = (y * W + x) * 3;
      samples.push([labData[idxL], labData[idxL + 1], labData[idxL + 2]]);
      const rx = W - 1 - x;
      const idxR = (y * W + rx) * 3;
      samples.push([labData[idxR], labData[idxR + 1], labData[idxR + 2]]);
    }
  }
  // Bottom outer 10% corners only (avoid floor shadow bias under feet)
  const cornerW = Math.max(4, Math.floor(W * 0.1));
  for (let y = Math.max(0, H - topBand); y < H; y++) {
    for (let x = 0; x < cornerW; x++) {
      const idxL = (y * W + x) * 3;
      samples.push([labData[idxL], labData[idxL + 1], labData[idxL + 2]]);
      const rx = W - 1 - x;
      const idxR = (y * W + rx) * 3;
      samples.push([labData[idxR], labData[idxR + 1], labData[idxR + 2]]);
    }
  }

  // Non-drifting greedy clustering in Lab space (up to 8 clusters, radius = 15 Lab units)
  const clusters = [];
  const radiusSq = 15 * 15;
  for (const s of samples) {
    let best = null;
    let bestDist = Infinity;
    for (const c of clusters) {
      const dl = s[0] - c.L;
      const da = s[1] - c.a;
      const db = s[2] - c.b;
      const d2 = dl * dl + da * da + db * db;
      if (d2 < bestDist) {
        bestDist = d2;
        best = c;
      }
    }
    if (best && bestDist <= radiusSq) {
      best.count++;
      const inv = 1 / best.count;
      best.L += (s[0] - best.L) * inv;
      best.a += (s[1] - best.a) * inv;
      best.b += (s[2] - best.b) * inv;
      best.sumDistSq += bestDist;
    } else if (clusters.length < 8) {
      clusters.push({ L: s[0], a: s[1], b: s[2], count: 1, sumDistSq: 0 });
    }
  }

  for (const c of clusters) {
    c.std = Math.sqrt(c.sumDistSq / Math.max(1, c.count));
  }
  clusters.sort((a, b) => b.count - a.count);
  return clusters;
}

function findSubjectAnchor(rgba, W, H, isGrayscale, borderClusters = []) {
  const xStart = Math.floor(W * 0.21);
  const xEnd = Math.ceil(W * 0.79);
  const yStart = Math.floor(H * 0.02);
  const yEnd = Math.ceil(H * 0.38);
  const subW = xEnd - xStart;
  const subH = yEnd - yStart;
  if (subW < 12 || subH < 12) return { found: false, cx: W * 0.5 };

  const runPass = (relaxedDarkSkin) => {
    const matchesBorder = (r, g, b) => {
      if (!borderClusters.length) return false;
      const [L, a, bb] = rgbToLab(r, g, b);
      for (const c of borderClusters) {
        if (c.count < 20) continue;
        if (relaxedDarkSkin && c.L < 58) continue;
        if (Math.hypot(L - c.L, a - c.a, bb - c.b) < 15) return true;
      }
      return false;
    };

    const skinMap = new Uint8Array(subW * subH);
    const maxRgRatio = relaxedDarkSkin ? 2.60 : 2.05;
    for (let y = yStart; y < yEnd; y++) {
      for (let x = xStart; x < xEnd; x++) {
        const idx = (y * W + x) * 4;
        const r = rgba[idx];
        const g = rgba[idx + 1];
        const b = rgba[idx + 2];
        let isSkin = isSkinPixelYCbCr(r, g, b);
        let lcrOk = true;
        if (relaxedDarkSkin) {
          // Low-key tungsten indoor dark skin fallback (avoids coral/red shirts with cr > 156)
          const [ly, lcb, lcr] = rgbToYCbCr(r, g, b);
          isSkin =
            ly >= 16 &&
            r >= 22 &&
            lcb >= 78 &&
            lcb <= 128 &&
            lcr >= 131 &&
            lcr <= 156 &&
            r >= g * 1.02 &&
            r > b;
          lcrOk = lcr <= 156;
        }
        if (isSkin && lcrOk && r <= g * maxRgRatio && !matchesBorder(r, g, b)) {
          skinMap[(y - yStart) * subW + (x - xStart)] = 1;
        }
      }
    }

    const visited = new Uint8Array(subW * subH);
    const q = new Int32Array(subW * subH);
    let bestFace = null;
    const minArea = relaxedDarkSkin
      ? Math.max(18, W * H * 0.0005)
      : Math.max(16, W * H * 0.0012);

    for (let i = 0; i < subW * subH; i++) {
      if (!skinMap[i] || visited[i]) continue;
      let head = 0;
      let tail = 0;
      visited[i] = 1;
      q[tail++] = i;
      let area = 0;
      let sumX = 0;
      let minX = subW;
      let maxX = 0;
      let minY = subH;
      let maxY = 0;
      const rowCounts = new Int32Array(subH);

      while (head < tail) {
        const p = q[head++];
        const lx = p % subW;
        const ly = (p - lx) / subW;
        area++;
        sumX += lx;
        rowCounts[ly]++;
        if (lx < minX) minX = lx;
        if (lx > maxX) maxX = lx;
        if (ly < minY) minY = ly;
        if (ly > maxY) maxY = ly;

        if (lx > 0 && skinMap[p - 1] && !visited[p - 1]) { visited[p - 1] = 1; q[tail++] = p - 1; }
        if (lx < subW - 1 && skinMap[p + 1] && !visited[p + 1]) { visited[p + 1] = 1; q[tail++] = p + 1; }
        if (ly > 0 && skinMap[p - subW] && !visited[p - subW]) { visited[p - subW] = 1; q[tail++] = p - subW; }
        if (ly < subH - 1 && skinMap[p + subW] && !visited[p + subW]) { visited[p + subW] = 1; q[tail++] = p + subW; }
      }

      if (area < minArea) continue;
      const bh = maxY - minY + 1;
      const upperRows = [];
      const uEnd = Math.min(maxY, minY + Math.max(4, Math.min(Math.round(H * 0.085), Math.floor(bh * 0.36))));
      let upperArea = 0;
      let upperSumX = 0;
      for (let ly = minY; ly <= uEnd; ly++) {
        if (rowCounts[ly] > 0) upperRows.push(rowCounts[ly]);
      }
      upperRows.sort((a, b) => a - b);
      const faceW = upperRows.length > 0 ? upperRows[Math.floor(upperRows.length * 0.7)] : (maxX - minX + 1);
      if (faceW < 5 || faceW > W * 0.34) continue;

      const upperSpanW = upperRows.length > 0 ? upperRows[upperRows.length - 1] : (maxX - minX + 1);
      if (upperSpanW > W * 0.38 || (bh < H * 0.18 && (maxX - minX + 1) / Math.max(1, bh) > 1.9)) continue;

      // Use upper head rows for horizontal center when component extends into wide bare chest/arms
      for (let k = 0; k < tail; k++) {
        const p = q[k];
        const lx = p % subW;
        const ly = (p - lx) / subW;
        if (ly <= uEnd + Math.round(H * 0.04)) {
          upperArea++;
          upperSumX += lx;
        }
      }
      const cx = xStart + (upperArea >= 8 ? upperSumX / upperArea : sumX / area);
      const topY = yStart + minY;
      const estHeadH = clamp(Math.min(bh, faceW * 1.42), faceW * 1.05, H * 0.36);
      const botY = Math.min(yStart + maxY, Math.round(topY + estHeadH));
      const cy = (topY + botY) / 2;

      const centerProx = 1 - Math.min(0.85, Math.abs(cx / W - 0.5) * (relaxedDarkSkin ? 1.15 : 1.9));
      const upperProx = 1 - Math.min(0.85, Math.max(0, cy / H - 0.05) * 2.2);
      // Score using capped upper head area so face+chest connected blobs don't get penalized or outranked by chest patches
      const headAreaEst = Math.min(area, Math.round(faceW * estHeadH * 0.85));
      const score = headAreaEst * centerProx * upperProx;

      if (!bestFace || score > bestFace.score) {
        bestFace = { found: true, cx, topY, botY, faceW, headH: estHeadH, score };
      }
    }
    return bestFace;
  };

  if (!isGrayscale) {
    const primaryFace = runPass(false);
    if (primaryFace) return primaryFace;
    const fallbackDarkFace = runPass(true);
    if (fallbackDarkFace) return fallbackDarkFace;
  }

  return { found: false, cx: W * 0.5 };
}

function buildRowMarginClusters(labData, W, H) {
  const bandH = 12;
  const numBands = Math.ceil(H / bandH);
  const marginW = Math.max(3, Math.floor(W * 0.055));
  const bands = new Array(numBands);

  for (let b = 0; b < numBands; b++) {
    const y0 = b * bandH;
    const y1 = Math.min(H, y0 + bandH);
    const clusters = [];
    const radiusSq = 16 * 16;

    for (let y = y0; y < y1; y++) {
      for (let x = 0; x < marginW; x += 2) {
        for (const px of [x, W - 1 - x]) {
          const idx = (y * W + px) * 3;
          const L = labData[idx];
          const a = labData[idx + 1];
          const bb = labData[idx + 2];
          let best = null;
          let bestDist = Infinity;
          for (const c of clusters) {
            const d2 = (L - c.L) ** 2 + (a - c.a) ** 2 + (bb - c.b) ** 2;
            if (d2 < bestDist) {
              bestDist = d2;
              best = c;
            }
          }
          if (best && bestDist <= radiusSq) {
            best.count++;
            const inv = 1 / best.count;
            best.L += (L - best.L) * inv;
            best.a += (a - best.a) * inv;
            best.b += (bb - best.b) * inv;
          } else if (clusters.length < 4) {
            clusters.push({ L, a, b: bb, count: 1 });
          }
        }
      }
    }
    bands[b] = clusters;
  }
  return { bands, bandH };
}

function segmentPersonMask(rgba, W, H) {
  const N = W * H;
  const labData = new Float32Array(N * 3);
  const luma = new Float32Array(N);

  let chromaSum = 0;
  let chromaSamples = 0;
  for (let i = 0; i < N; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const [L, a, bb] = rgbToLab(r, g, b);
    labData[i * 3] = L;
    labData[i * 3 + 1] = a;
    labData[i * 3 + 2] = bb;
    luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    if ((i & 7) === 0) {
      chromaSum += Math.abs(r - g) + Math.abs(g - b);
      chromaSamples++;
    }
  }
  const isGrayscale = chromaSum / Math.max(1, chromaSamples) < 6.5;

  // Respect real alpha if image already has transparent background
  let transparentBorderCount = 0;
  let borderSamples = 0;
  for (let x = 0; x < W; x++) {
    borderSamples += 2;
    if (rgba[x * 4 + 3] < 245) transparentBorderCount++;
    if (rgba[((H - 1) * W + x) * 4 + 3] < 245) transparentBorderCount++;
  }
  if (transparentBorderCount > borderSamples * 0.2) {
    const faceAnchor = findSubjectAnchor(rgba, W, H, isGrayscale, []);
    const mask = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      mask[i] = rgba[i * 4 + 3] >= 32 ? 1 : 0;
    }
    return { mask, luma, labData, usedExistingAlpha: true, faceAnchor, isGrayscale, borderClusters: [] };
  }

  const clusters = buildBorderClusters(rgba, W, H, labData);
  const faceAnchor = findSubjectAnchor(rgba, W, H, isGrayscale, clusters);
  const cxAnchor = faceAnchor.cx;
  const rowMargins = buildRowMarginClusters(labData, W, H);
  const primaryCluster = clusters[0] || { L: 95, a: 0, b: 0, std: 5 };
  const bgSpread = clamp(primaryCluster.std, 3, 18);
  const bgIsDark = !isGrayscale && primaryCluster.L < 24;

  // Compute Sobel gradient magnitude on L* + color (boosted in dark regions for dark-on-dark separation)
  const gradMag = new Float32Array(N);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const idx = y * W + x;
      const gxL =
        -labData[((y - 1) * W + (x - 1)) * 3] +
        labData[((y - 1) * W + (x + 1)) * 3] -
        2 * labData[(y * W + (x - 1)) * 3] +
        2 * labData[(y * W + (x + 1)) * 3] -
        labData[((y + 1) * W + (x - 1)) * 3] +
        labData[((y + 1) * W + (x + 1)) * 3];
      const gyL =
        -labData[((y - 1) * W + (x - 1)) * 3] -
        2 * labData[((y - 1) * W + x) * 3] -
        labData[((y - 1) * W + (x + 1)) * 3] +
        labData[((y + 1) * W + (x - 1)) * 3] +
        2 * labData[((y + 1) * W + x) * 3] +
        labData[((y + 1) * W + (x + 1)) * 3];
      const gxa = labData[(y * W + (x + 1)) * 3 + 1] - labData[(y * W + (x - 1)) * 3 + 1];
      const gxb = labData[(y * W + (x + 1)) * 3 + 2] - labData[(y * W + (x - 1)) * 3 + 2];
      const darkBoost = bgIsDark && labData[idx * 3] < 32 ? 1.45 : 1.0;
      gradMag[idx] = Math.sqrt(gxL * gxL + gyL * gyL) * 0.25 * darkBoost + Math.hypot(gxa, gxb) * 1.5;
    }
  }

  // Distance to nearest significant global border cluster (count >= 18) OR row-local outer margin cluster
  const minDist = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    const band = rowMargins.bands[Math.min(rowMargins.bands.length - 1, Math.floor(y / rowMargins.bandH))];
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const L = labData[i * 3];
      const a = labData[i * 3 + 1];
      const b = labData[i * 3 + 2];
      let best = Infinity;
      for (let c = 0; c < clusters.length; c++) {
        const cl = clusters[c];
        if (cl.count < 18 && clusters.length > 1) continue;
        let d = Math.hypot(L - cl.L, a - cl.a, b - cl.b);
        if (bgIsDark && cl.L < 28 && L < 36) {
          d += Math.abs(L - cl.L) * 0.65;
        }
        if (d < best) best = d;
      }
      // Weight row-local margin clusters outside core body column so floor/carpet/grass bands are cleanly removed
      const distFromCenter = Math.abs(x - cxAnchor) / Math.max(1, W);
      if (distFromCenter > 0.14) {
        for (let c = 0; c < band.length; c++) {
          const cl = band[c];
          let d = Math.hypot(L - cl.L, a - cl.a, b - cl.b);
          if (bgIsDark && cl.L < 28 && L < 36) {
            d += Math.abs(L - cl.L) * 0.65;
          }
          if (d < best) best = d;
        }
      }
      minDist[i] = best;
    }
  }

  // Thresholds adapted to background luminance & variance
  const floodBgThresh = bgIsDark
    ? clamp(6.5 + bgSpread * 0.75, 7.5, 13.5)
    : clamp(12 + bgSpread * 1.15, 13, 30);
  const edgeBarrier = bgIsDark ? 7.5 : (isGrayscale ? 8.5 : 11.5);
  const interiorBgThresh = bgIsDark
    ? clamp(6.0 + bgSpread * 0.55, 6.5, 12.0)
    : clamp(9.5 + bgSpread * 0.65, 10, 21);

  // Build initial foreground palette from tight central body spine & face anchor (GrabCut-style)
  const fgSamples = [];
  const spineHalfW = Math.max(3, Math.floor(W * 0.055));
  const spineY0 = faceAnchor?.found ? Math.max(0, Math.floor(faceAnchor.botY)) : Math.floor(H * 0.16);
  const spineY1 = Math.floor(H * 0.68);
  for (let y = spineY0; y < spineY1; y += 2) {
    for (let x = Math.max(0, Math.round(cxAnchor - spineHalfW)); x <= Math.min(W - 1, Math.round(cxAnchor + spineHalfW)); x += 2) {
      const i = y * W + x;
      if (minDist[i] > (bgIsDark ? 7.5 : 14.0) || gradMag[i] > 6.5) {
        fgSamples.push([labData[i * 3], labData[i * 3 + 1], labData[i * 3 + 2]]);
      }
    }
  }
  if (fgSamples.length < 16) {
    for (let y = spineY0; y < spineY1; y += 3) {
      for (let x = Math.max(0, Math.round(cxAnchor - spineHalfW)); x <= Math.min(W - 1, Math.round(cxAnchor + spineHalfW)); x += 3) {
        const i = y * W + x;
        if (minDist[i] > 3.5) {
          fgSamples.push([labData[i * 3], labData[i * 3 + 1], labData[i * 3 + 2]]);
        }
      }
    }
  }
  const buildLabPalette = (pts, maxClusters = 5) => {
    const out = [];
    const rSq = 18 * 18;
    for (const s of pts) {
      let best = null;
      let bestD = Infinity;
      for (const c of out) {
        const d2 = (s[0] - c.L) ** 2 + (s[1] - c.a) ** 2 + (s[2] - c.b) ** 2;
        if (d2 < bestD) { bestD = d2; best = c; }
      }
      if (best && bestD <= rSq) {
        best.count++;
        const inv = 1 / best.count;
        best.L += (s[0] - best.L) * inv;
        best.a += (s[1] - best.a) * inv;
        best.b += (s[2] - best.b) * inv;
      } else if (out.length < maxClusters) {
        out.push({ L: s[0], a: s[1], b: s[2], count: 1 });
      }
    }
    return out;
  };
  let fgClusters = buildLabPalette(fgSamples, 5);

  // 2-iteration Lab posterior likelihood + border floodfill refinement (fast squared Lab math, unrolled BFS)
  const posteriorFg = new Uint8Array(N);
  const bgVisited = new Uint8Array(N);
  const queue = new Int32Array(N);
  const minFgDist = new Float32Array(N);

  const computeFgDistPass = () => {
    const numFc = fgClusters.length;
    if (numFc === 0) {
      minFgDist.fill(999);
      return;
    }
    for (let i = 0; i < N; i++) {
      const L = labData[i * 3];
      const a = labData[i * 3 + 1];
      const bb = labData[i * 3 + 2];
      let bestSq = 999 * 999;
      for (let c = 0; c < numFc; c++) {
        const fc = fgClusters[c];
        const dL = L - fc.L;
        const da = a - fc.a;
        const db = bb - fc.b;
        const d2 = dL * dL + da * da + db * db;
        if (d2 < bestSq) bestSq = d2;
      }
      minFgDist[i] = Math.sqrt(bestSq);
    }
  };

  const faceTopBound = faceAnchor?.found ? Math.max(0, Math.floor(faceAnchor.topY - 4)) : 0;
  const faceBotBound = faceAnchor?.found ? Math.min(H - 1, Math.ceil(faceAnchor.botY + H * 0.05)) : Math.floor(H * 0.32);
  const faceHalfBoxX = faceAnchor?.found ? Math.max(6, (faceAnchor.faceW || 12) * 0.68) : W * 0.075;

  for (let iter = 0; iter < 2; iter++) {
    computeFgDistPass();
    bgVisited.fill(0);
    let qHead = 0;
    let qTail = 0;

    const pushSeed = (idx) => {
      if (!bgVisited[idx] && minDist[idx] <= floodBgThresh * 1.35) {
        bgVisited[idx] = 1;
        queue[qTail++] = idx;
      }
    };

    for (let x = 0; x < W; x++) {
      pushSeed(x);
      if (H > 2) pushSeed(W + x);
      if (x < cxAnchor - W * 0.16 || x > cxAnchor + W * 0.16) {
        pushSeed((H - 1) * W + x);
        if (H > 2) pushSeed((H - 2) * W + x);
      }
    }
    for (let y = 0; y < H; y++) {
      pushSeed(y * W);
      pushSeed(y * W + (W - 1));
      if (W > 2) {
        pushSeed(y * W + 1);
        pushSeed(y * W + (W - 2));
      }
    }

    const tryVisit = (nIdx) => {
      if (bgVisited[nIdx]) return;
      const nx = nIdx % W;
      const distRatio = Math.abs(nx - cxAnchor) / Math.max(1, W);
      // If pixel clearly matches foreground model more than background model inside core body zone, resist floodfill
      if (distRatio < 0.18 && minDist[nIdx] > (bgIsDark ? 5.0 : 8.0) && minFgDist[nIdx] + (bgIsDark ? 2.5 : 5.0) < minDist[nIdx]) return;
      const ny = (nIdx - nx) / W;
      const nearCenterAxis = distRatio < 0.08 && ny > H * 0.10 && ny < H * 0.90;
      const localThresh = nearCenterAxis ? floodBgThresh * 0.42 : floodBgThresh;
      // On dark backdrops, protect dark garments inside core torso only when closer to fg than bg
      if (bgIsDark && distRatio < 0.24 && ny > faceBotBound && minDist[nIdx] > 5.5 && minFgDist[nIdx] + 1.5 < minDist[nIdx]) return;
      // Allow floodfill across patterned background internal edges when pixel strongly matches background palette
      const strongBgAcrossPattern =
        !bgIsDark &&
        minDist[nIdx] <= floodBgThresh * 0.68 &&
        (distRatio > 0.18 || minDist[nIdx] + 5.5 < minFgDist[nIdx]);
      if (minDist[nIdx] <= localThresh && (gradMag[nIdx] < edgeBarrier || strongBgAcrossPattern)) {
        bgVisited[nIdx] = 1;
        queue[qTail++] = nIdx;
      }
    };

    while (qHead < qTail) {
      const idx = queue[qHead++];
      const x = idx % W;
      const y = (idx - x) / W;
      if (x > 0) tryVisit(idx - 1);
      if (x < W - 1) tryVisit(idx + 1);
      if (y > 0) tryVisit(idx - W);
      if (y < H - 1) tryVisit(idx + W);
    }

    // Recompute foreground mask & refresh fgClusters on iteration 0
    const nextFgSamples = [];
    for (let y = 0; y < H; y++) {
      const inCenterY = y > H * 0.14 && y < H * 0.68;
      const inFaceY = y >= faceTopBound && y <= faceBotBound;
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const r = rgba[idx * 4];
        const g = rgba[idx * 4 + 1];
        const b = rgba[idx * 4 + 2];
        const isSkin = !isGrayscale && isSkinPixelYCbCr(r, g, b);
        const nx = Math.abs(x - cxAnchor) / Math.max(1, W);
        const inFaceZone = Math.abs(x - cxAnchor) <= faceHalfBoxX && inFaceY;
        const centerProtect = nx < 0.075 && inCenterY;

        const dFg = minFgDist[idx];
        const spatialPrior = nx < 0.22 ? 6.0 : nx > 0.36 ? -8.0 : 0;
        const fgScore = minDist[idx] - 0.85 * dFg + spatialPrior + 0.3 * gradMag[idx];

        if (bgVisited[idx]) {
          // Rescue ONLY tight face/neck skin (not matching bg) or high-posterior central torso edges
          posteriorFg[idx] =
            ((isSkin && inFaceZone && minDist[idx] > floodBgThresh * 0.78) ||
              (nx < 0.16 && fgScore > 8 && gradMag[idx] > 4))
              ? 1
              : 0;
        } else if (
          !centerProtect &&
          !(isSkin && inFaceZone) &&
          ((minDist[idx] < interiorBgThresh && gradMag[idx] < (bgIsDark ? 6.0 : 9.0) && fgScore < 2.5) ||
            (iter === 1 && !bgIsDark && nx > 0.08 && minDist[idx] < floodBgThresh * 0.62 && minDist[idx] + 5.0 < minFgDist[idx]))
        ) {
          posteriorFg[idx] = 0;
        } else {
          posteriorFg[idx] = 1;
        }

        if (
          iter === 0 &&
          posteriorFg[idx] === 1 &&
          nx < 0.22 &&
          (idx & 3) === 0 &&
          (minDist[idx] > (bgIsDark ? 5.5 : 8.0) || (!bgVisited[idx] && nx < 0.12 && inCenterY))
        ) {
          nextFgSamples.push([labData[idx * 3], labData[idx * 3 + 1], labData[idx * 3 + 2]]);
        }
      }
    }
    if (iter === 0 && nextFgSamples.length >= 24) {
      fgClusters = buildLabPalette(nextFgSamples, 5);
    }
  }

  const mask = posteriorFg;

  // 3) 3x3 morphological close (dilate then erode) to fill tiny fabric/button holes
  const temp = new Uint8Array(N);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const idx = y * W + x;
      if (
        mask[idx] ||
        mask[idx - 1] ||
        mask[idx + 1] ||
        mask[idx - W] ||
        mask[idx + W]
      ) {
        temp[idx] = 1;
      }
    }
  }
  const closed = new Uint8Array(N);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const idx = y * W + x;
      if (
        temp[idx] &&
        temp[idx - 1] &&
        temp[idx + 1] &&
        temp[idx - W] &&
        temp[idx + W]
      ) {
        closed[idx] = 1;
      }
    }
  }

  // 4) 3x3 morphological open (erode then dilate) to drop stray 1px background specks
  temp.fill(0);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const idx = y * W + x;
      if (
        closed[idx] &&
        closed[idx - 1] &&
        closed[idx + 1] &&
        closed[idx - W] &&
        closed[idx + W]
      ) {
        temp[idx] = 1;
      }
    }
  }
  const clean = new Uint8Array(N);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const idx = y * W + x;
      if (
        temp[idx] ||
        temp[idx - 1] ||
        temp[idx + 1] ||
        temp[idx - W] ||
        temp[idx + W]
      ) {
        clean[idx] = 1;
      }
    }
  }

  // 5) Connected-component extraction: keep largest central component (+ vertically aligned parts)
  const compIds = new Int32Array(N);
  const compStats = [];
  let nextComp = 1;
  const bfsQ = new Int32Array(N);

  for (let i = 0; i < N; i++) {
    if (!clean[i] || compIds[i] !== 0) continue;
    const cid = nextComp++;
    let head = 0;
    let tail = 0;
    compIds[i] = cid;
    bfsQ[tail++] = i;

    let area = 0;
    let sumX = 0;
    let minX = W;
    let maxX = 0;
    let minY = H;
    let maxY = 0;

    while (head < tail) {
      const p = bfsQ[head++];
      const x = p % W;
      const y = (p - x) / W;
      area++;
      sumX += x;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      if (x > 0 && clean[p - 1] && compIds[p - 1] === 0) {
        compIds[p - 1] = cid;
        bfsQ[tail++] = p - 1;
      }
      if (x < W - 1 && clean[p + 1] && compIds[p + 1] === 0) {
        compIds[p + 1] = cid;
        bfsQ[tail++] = p + 1;
      }
      if (y > 0 && clean[p - W] && compIds[p - W] === 0) {
        compIds[p - W] = cid;
        bfsQ[tail++] = p - W;
      }
      if (y < H - 1 && clean[p + W] && compIds[p + W] === 0) {
        compIds[p + W] = cid;
        bfsQ[tail++] = p + W;
      }
    }

    const cx = sumX / Math.max(1, area);
    const centerBias = Math.exp(-(((cx - cxAnchor) / Math.max(1, 0.28 * W)) ** 2));
    compStats.push({ cid, area, score: area * centerBias, cx, minX, maxX, minY, maxY });
  }

  if (compStats.length === 0) {
    return { mask: clean, luma, labData, usedExistingAlpha: false, faceAnchor, isGrayscale, borderClusters: clusters };
  }

  compStats.sort((a, b) => b.score - a.score);
  const main = compStats[0];
  const kept = new Set([main.cid]);

  // Keep secondary pieces (e.g., head separated by white collar, or shoes below cropped hem)
  // ONLY if they align horizontally near cxAnchor / main torso
  for (let i = 1; i < compStats.length; i++) {
    const c = compStats[i];
    if (
      c.area >= Math.max(25, main.area * 0.035) &&
      Math.abs(c.cx - cxAnchor) <= W * 0.22 &&
      c.cx >= main.minX - 6 &&
      c.cx <= main.maxX + 6
    ) {
      kept.add(c.cid);
    }
  }

  const finalMask = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    if (kept.has(compIds[i])) finalMask[i] = 1;
  }

  return { mask: finalMask, luma, labData, usedExistingAlpha: false, faceAnchor, isGrayscale, borderClusters: clusters };
}

// ─── Anatomical Scanline Landmarking ─────────────────────────────────────────

function getRowSegments(mask, W, y) {
  const rowOffset = y * W;
  const segments = [];
  let inSeg = false;
  let start = 0;
  for (let x = 0; x < W; x++) {
    const v = mask[rowOffset + x];
    if (v && !inSeg) {
      inSeg = true;
      start = x;
    } else if (!v && inSeg) {
      inSeg = false;
      segments.push({ start, end: x - 1, width: x - start, center: (start + x - 1) / 2 });
    }
  }
  if (inSeg) {
    segments.push({ start, end: W - 1, width: W - start, center: (start + W - 1) / 2 });
  }
  return segments;
}

/**
 * Pick the inner torso segment on row y, separating out arms when an arm-torso
 * background gap exists OR detecting internal sleeve/arm seams when arms sit flush.
 */
function measureRowTorsoSpan(mask, labData, W, y, xCenter, expectedMaxHalfW, seamOpts = {}) {
  const segs = getRowSegments(mask, W, y);
  if (segs.length === 0) return null;

  const {
    triggerWidthMult = 2.15,
    minSearchMult = 0.68,
    maxSearchMult = 1.08,
    minGrad = 9.5,
    minKeepMult = 1.15,
    rgba = null,
    isGrayscale = false,
    stripBareArms = false,
    allowAsymTrim = false,
  } = seamOpts;

  // Prefer segment containing xCenter (or closest center to xCenter)
  let best = segs[0];
  let bestScore = Infinity;
  for (const seg of segs) {
    const containsCenter = xCenter >= seg.start && xCenter <= seg.end;
    const dist = containsCenter ? 0 : Math.abs(seg.center - xCenter);
    // Penalize tiny 1-2px fragments
    const sizePenalty = seg.width < 4 ? 100 : 0;
    const score = dist + sizePenalty;
    if (score < bestScore) {
      bestScore = score;
      best = seg;
    }
  }

  let left = best.start;
  let right = best.end;
  let width = best.width;
  const rowOff = y * W;

  // Step A: Clothed-torso bare-arm separation — when central torso core is non-skin fabric,
  // strip outer flush bare-skin arm runs resting against the dress/shirt/swimsuit flanks.
  if (stripBareArms && !isGrayscale && rgba && expectedMaxHalfW > 0 && width >= Math.max(16, expectedMaxHalfW * 1.15)) {
    const cxInt = clamp(Math.round(xCenter), left, right);
    const coreHalf = clamp(Math.floor(expectedMaxHalfW * 0.34), 4, 14);
    let coreTotal = 0;
    let coreSkin = 0;
    for (let x = Math.max(left, cxInt - coreHalf); x <= Math.min(right, cxInt + coreHalf); x++) {
      if (!mask[rowOff + x]) continue;
      coreTotal++;
      const p4 = (rowOff + x) * 4;
      if (isSkinPixelYCbCr(rgba[p4], rgba[p4 + 1], rgba[p4 + 2])) coreSkin++;
    }
    if (coreTotal >= 5 && coreSkin / coreTotal < 0.25) {
      const minSideKeep = Math.max(6, Math.floor(expectedMaxHalfW * 0.62));
      const scanLeftStop = Math.round(xCenter - minSideKeep);
      if (left < scanLeftStop) {
        let skinRun = 0;
        let nonSkinStreak = 0;
        let candidateLeft = left;
        for (let x = left; x <= scanLeftStop; x++) {
          const p4 = (rowOff + x) * 4;
          const pxSkin = isSkinPixelYCbCr(rgba[p4], rgba[p4 + 1], rgba[p4 + 2]);
          if (pxSkin) {
            skinRun++;
            nonSkinStreak = 0;
            candidateLeft = x + 1;
          } else {
            nonSkinStreak++;
            if (nonSkinStreak >= 3) break;
            if (skinRun === 0 && x - left >= 2) break;
          }
        }
        if (skinRun >= 4 && candidateLeft > left && candidateLeft <= scanLeftStop) {
          left = candidateLeft;
        }
      }

      const scanRightStop = Math.round(xCenter + minSideKeep);
      if (right > scanRightStop) {
        let skinRun = 0;
        let nonSkinStreak = 0;
        let candidateRight = right;
        for (let x = right; x >= scanRightStop; x--) {
          const p4 = (rowOff + x) * 4;
          const pxSkin = isSkinPixelYCbCr(rgba[p4], rgba[p4 + 1], rgba[p4 + 2]);
          if (pxSkin) {
            skinRun++;
            nonSkinStreak = 0;
            candidateRight = x - 1;
          } else {
            nonSkinStreak++;
            if (nonSkinStreak >= 3) break;
            if (skinRun === 0 && right - x >= 2) break;
          }
        }
        if (skinRun >= 4 && candidateRight < right && candidateRight >= scanRightStop) {
          right = candidateRight;
        }
      }
      width = right - left + 1;
    }
  }

  // Step B: Per-side asymmetric flush-arm / background-leak protection — ONLY when an actual background gap
  // already separates the clean side (segs.length >= 2) while the opposite side protrudes markedly (> 1.35x).
  if (allowAsymTrim && segs.length >= 2 && expectedMaxHalfW > 0) {
    const dL = xCenter - left;
    const dR = right - xCenter;
    if (dL >= 5 && dR >= 5) {
      const dMin = Math.min(dL, dR);
      const dMax = Math.max(dL, dR);
      if (dMax > dMin * 1.35) {
        const rightProtrudes = dR > dL;
        const dxLo = Math.max(5, Math.floor(dMin * 0.86));
        const dxHi = Math.min(Math.floor(dMax) - 2, Math.ceil(dMin * 1.18));
        let bestSeam = rightProtrudes ? right : left;
        let bestSeamGrad = 0;
        for (let dx = dxLo; dx <= dxHi; dx++) {
          const x = Math.round(rightProtrudes ? xCenter + dx : xCenter - dx);
          if (x <= left + 2 || x >= right - 2) continue;
          const idx1 = (rowOff + x - 1) * 3;
          const idx2 = (rowOff + x + 1) * 3;
          const grad = Math.hypot(
            labData[idx1] - labData[idx2],
            labData[idx1 + 1] - labData[idx2 + 1],
            labData[idx1 + 2] - labData[idx2 + 2]
          );
          if (grad > bestSeamGrad) {
            bestSeamGrad = grad;
            bestSeam = x;
          }
        }
        if (bestSeamGrad > minGrad) {
          if (rightProtrudes) right = bestSeam;
          else left = bestSeam;
        } else if (dMin >= expectedMaxHalfW * 0.56) {
          const cappedHalf = Math.round(dMin * 1.16);
          if (rightProtrudes) right = Math.min(right, Math.round(xCenter + cappedHalf));
          else left = Math.max(left, Math.round(xCenter - cappedHalf));
        }
        width = right - left + 1;
      }
    }
  }

  // Step C: If single wide segment exceeds expectedMaxHalfW * triggerWidthMult, check outer-torso arm-seam Lab edges
  // strictly outside [minSearchMult..maxSearchMult] * expectedMaxHalfW symmetrically so ties/zippers/folds
  // near the centerline never slice the torso.
  const isLeakedWallBand =
    segs.length === 1 && expectedMaxHalfW > 0 && best.start <= 5 && best.end >= W - 6 && width > W * 0.84;
  if (segs.length === 1 && expectedMaxHalfW > 0 && (width > expectedMaxHalfW * triggerWidthMult || isLeakedWallBand)) {
    const minSearchOffset = Math.max(6, Math.floor(expectedMaxHalfW * (isLeakedWallBand ? 0.54 : minSearchMult)));
    const maxSearchOffset = Math.min(Math.floor(width * 0.46), Math.floor(expectedMaxHalfW * maxSearchMult));

    let bestLeftSeam = left;
    let bestLeftGrad = 0;
    for (let dx = minSearchOffset; dx <= maxSearchOffset; dx++) {
      const x = Math.round(xCenter - dx);
      if (x <= left + 2 || x >= right - 2) continue;
      const idx1 = (rowOff + x - 1) * 3;
      const idx2 = (rowOff + x + 1) * 3;
      const grad = Math.hypot(
        labData[idx1] - labData[idx2],
        labData[idx1 + 1] - labData[idx2 + 1],
        labData[idx1 + 2] - labData[idx2 + 2]
      );
      if (grad > bestLeftGrad) {
        bestLeftGrad = grad;
        bestLeftSeam = x;
      }
    }

    let bestRightSeam = right;
    let bestRightGrad = 0;
    for (let dx = minSearchOffset; dx <= maxSearchOffset; dx++) {
      const x = Math.round(xCenter + dx);
      if (x <= left + 2 || x >= right - 2) continue;
      const idx1 = (rowOff + x - 1) * 3;
      const idx2 = (rowOff + x + 1) * 3;
      const grad = Math.hypot(
        labData[idx1] - labData[idx2],
        labData[idx1 + 1] - labData[idx2 + 1],
        labData[idx1 + 2] - labData[idx2 + 2]
      );
      if (grad > bestRightGrad) {
        bestRightGrad = grad;
        bestRightSeam = x;
      }
    }

    const leftOff = xCenter - bestLeftSeam;
    const rightOff = bestRightSeam - xCenter;
    const symDiff = Math.abs(leftOff - rightOff);
    if (
      bestLeftGrad > minGrad &&
      bestRightGrad > minGrad &&
      symDiff <= expectedMaxHalfW * 0.30 &&
      bestRightSeam - bestLeftSeam > expectedMaxHalfW * minKeepMult
    ) {
      left = bestLeftSeam;
      right = bestRightSeam;
      width = right - left + 1;
    }
    if (isLeakedWallBand && width > expectedMaxHalfW * 2.25) {
      width = Math.round(expectedMaxHalfW * 1.92);
    }
  }

  return { left, right, width, center: (left + right) / 2, segCount: segs.length };
}

function percentile(values, p) {
  if (!values || values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = clamp(Math.floor((sorted.length - 1) * p), 0, sorted.length - 1);
  return sorted[idx];
}

function median(values) {
  return percentile(values, 0.5);
}

function analyzeSilhouetteGeometry(mask, rgba, labData, luma, W, H, segMeta = {}) {
  const { faceAnchor, isGrayscale } = segMeta;
  const N = W * H;
  let fgPixels = 0;
  let fgLumaSum = 0;
  let yMin = H;
  let yMax = -1;
  let xMin = W;
  let xMax = -1;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (mask[idx]) {
        fgPixels++;
        fgLumaSum += luma[idx];
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
        if (x < xMin) xMin = x;
        if (x > xMax) xMax = x;
      }
    }
  }

  const fgRatio = fgPixels / Math.max(1, N);
  const lightingLuma = fgPixels > 0 ? Math.round(fgLumaSum / fgPixels) : 140;
  const unknowns = [];

  if (fgRatio < 0.08) unknowns.push('subject_area_small_low_contrast');
  if (fgRatio > 0.98) unknowns.push('subject_fills_entire_frame');

  const minSpanY = Math.min(16, Math.max(8, Math.floor(H * 0.45)));
  const minFgPx = Math.min(150, Math.max(40, Math.floor(N * 0.025)));
  if (yMax <= yMin + minSpanY || fgPixels < minFgPx) {
    return { valid: false, unknowns: ['insufficient_foreground_silhouette'], lightingLuma };
  }

  // Clamp yMin down when canopy/trees/ceiling headroom sits above a detected face (e.g. topY > 0.12*H)
  if (faceAnchor?.found && faceAnchor.topY > H * 0.12 && faceAnchor.topY - yMin > Math.max(14, faceAnchor.headH * 1.15)) {
    const maxHeadTop = Math.floor(faceAnchor.topY - Math.max(6, faceAnchor.headH * 0.55));
    if (yMin < maxHeadTop) {
      yMin = clamp(maxHeadTop, 0, yMax - minSpanY - 1);
    }
  }

  const subjH = yMax - yMin + 1;

  // Estimate stable centerline from face anchor + top 40% of figure (head + chest)
  const centerSamples = [];
  for (let y = yMin; y <= yMin + Math.floor(subjH * 0.42); y++) {
    const segs = getRowSegments(mask, W, y);
    if (segs.length > 0) {
      const widest = segs.reduce((a, b) => (b.width > a.width ? b : a));
      if (widest.width >= 4) centerSamples.push(widest.center);
    }
  }
  const xCenter = faceAnchor?.found
    ? faceAnchor.cx * 0.55 + (centerSamples.length > 0 ? median(centerSamples) : faceAnchor.cx) * 0.45
    : centerSamples.length > 0
      ? median(centerSamples)
      : (xMin + xMax) / 2;

  // First pass: measure raw central segment widths at normalized t = (y - yMin) / subjH
  const rawRows = new Array(subjH);
  for (let dy = 0; dy < subjH; dy++) {
    const y = yMin + dy;
    const segs = getRowSegments(mask, W, y);
    let centerSeg = null;
    if (segs.length > 0) {
      centerSeg = segs.reduce((best, seg) => {
        const dBest = xCenter >= best.start && xCenter <= best.end ? 0 : Math.abs(best.center - xCenter);
        const dSeg = xCenter >= seg.start && xCenter <= seg.end ? 0 : Math.abs(seg.center - xCenter);
        return dSeg < dBest ? seg : best;
      });
    }
    rawRows[dy] = { y, t: dy / Math.max(1, subjH - 1), segs, centerSeg };
  }

  // Detect framing before computing body ratios!
  // Check bottom edge contact, leg split in lower half, head-to-visible ratio, and bottom taper
  const touchesBottom = yMax >= H - Math.max(4, Math.round(H * 0.025));

  // Estimate head width & height in top 25% using robust percentile (resists 1-2px background/text touches)
  const prelimHeadWidths = [];
  let prelimChinDy = Math.floor(subjH * 0.14);
  for (let dy = Math.floor(subjH * 0.02); dy < Math.floor(subjH * 0.16); dy++) {
    const r = rawRows[dy];
    if (r?.centerSeg && r.centerSeg.width >= 4) {
      prelimHeadWidths.push(r.centerSeg.width);
    }
  }
  const prelimHeadW = prelimHeadWidths.length > 0 ? percentile(prelimHeadWidths, 0.72) : 0;
  const headWidthPx = Math.max(
    6,
    faceAnchor?.found && faceAnchor.faceW >= 8 && prelimHeadW > faceAnchor.faceW * 1.9
      ? faceAnchor.faceW * 1.55
      : prelimHeadW || subjH * 0.1
  );
  // Locate chin neck-pinch below head peak
  let neckPinchW = Infinity;
  for (let dy = Math.floor(subjH * 0.09); dy < Math.floor(subjH * 0.30); dy++) {
    const r = rawRows[dy];
    if (!r?.centerSeg) continue;
    if (r.centerSeg.width < neckPinchW && r.centerSeg.width >= 4) {
      neckPinchW = r.centerSeg.width;
      prelimChinDy = dy;
    }
    if (r.centerSeg.width > headWidthPx * 1.45 && dy > subjH * 0.12) {
      break;
    }
  }
  const crownEst = faceAnchor?.found
    ? Math.max(0, faceAnchor.topY - faceAnchor.headH * 0.16)
    : yMin;
  const effSubjH = Math.max(subjH * 0.5, yMax - crownEst + 1);
  const headVisFrac = prelimChinDy / Math.max(1, effSubjH);
  const faceHeadFrameRatio = faceAnchor?.found
    ? clamp((faceAnchor.headH * 1.12) / Math.max(1, H), 0.05, 0.36)
    : null;
  const faceChinRelToSubj = faceAnchor?.found
    ? clamp((faceAnchor.botY - crownEst) / Math.max(1, effSubjH), 0.05, 0.55)
    : null;
  const scanHeadFrameRatio = clamp((headWidthPx * 1.38) / Math.max(1, H), 0.05, 0.36);
  const effHeadFrameRatio = faceHeadFrameRatio !== null
    ? Math.min(faceHeadFrameRatio, scanHeadFrameRatio * 1.15)
    : scanHeadFrameRatio;

  // Search t in [0.14, 0.48] (widened to handle cropped upper-body shots where shoulders sit around t=0.25..0.38)
  const upperChestWidths = rawRows
    .filter((r) => r.t >= 0.14 && r.t <= 0.48 && r.centerSeg && r.centerSeg.width > headWidthPx * 1.35)
    .map((r) => r.centerSeg.width);
  const prelimShoulderW = Math.max(headWidthPx * 1.5, percentile(upperChestWidths, 0.8) || subjH * 0.24);

  const midWidths = rawRows
    .filter((r) => r.t >= 0.45 && r.t <= 0.65 && r.centerSeg)
    .map((r) => r.centerSeg.width);
  const prelimMidW = median(midWidths) || prelimShoulderW * 0.85;

  const bottomRows = rawRows.filter((r) => r.t >= 0.84 && r.t <= 0.96 && r.segs.length > 0);
  const bottomTotalWidths = bottomRows.map((r) => r.segs.reduce((s, seg) => s + seg.width, 0));
  const bottomMaxSpanWidths = bottomRows.map((r) => {
    const left = Math.min(...r.segs.map((s) => s.start));
    const right = Math.max(...r.segs.map((s) => s.end));
    return right - left + 1;
  });
  const bottomW = median(bottomTotalWidths) || 0;
  const bottomSpanW = median(bottomMaxSpanWidths) || 0;

  // Ankle-zone taper check (t in [0.76, 0.91]) avoids wide shoe soles at bottom edge masking slim ankles
  const ankleRows = rawRows.filter((r) => r.t >= 0.76 && r.t <= 0.91 && r.segs.length > 0);
  const ankleTotalWidths = ankleRows.map((r) => r.segs.reduce((s, seg) => s + seg.width, 0));
  const ankleW = ankleTotalWidths.length > 0 ? percentile(ankleTotalWidths, 0.25) : bottomW;

  // True leg split: >= 2 leg segments straddling xCenter with NO central torso segment covering xCenter
  const lowerRows = rawRows.filter((r) => r.t >= 0.58 && r.t <= 0.88);
  const isSplitLegRow = (r) => {
    if (r.segs.length < 2) return false;
    const hasCentralTorso = r.segs.some(
      (s) => xCenter >= s.start + 3 && xCenter <= s.end - 3 && s.width >= headWidthPx * 0.7
    );
    if (hasCentralTorso) return false;
    const leftSeg = r.segs.find((s) => s.center < xCenter && s.width >= 3);
    const rightSeg = r.segs.find((s) => s.center > xCenter && s.width >= 3);
    return Boolean(leftSeg && rightSeg);
  };
  const splitRowsCount = lowerRows.filter(isSplitLegRow).length;
  const hasLegSplit = lowerRows.length > 0 && splitRowsCount / lowerRows.length >= 0.22;
  const midThighRows = rawRows.filter((r) => r.t >= 0.58 && r.t <= 0.73);
  const hasMidThighSplit =
    midThighRows.length > 0 && midThighRows.filter(isSplitLegRow).length / midThighRows.length >= 0.28;

  const aspectSubj = subjH / Math.max(1, prelimShoulderW);

  let framing = 'full_body';
  const directFaceFrac = faceAnchor?.found ? faceAnchor.headH / Math.max(1, H) : null;
  const spansFullVertical = effSubjH >= H * 0.62 && yMax >= H * 0.76;
  const hasAnkleTaper =
    (bottomTotalWidths.length > 0 && bottomW > 0 && bottomW <= Math.max(prelimMidW, prelimShoulderW) * 0.72 && (directFaceFrac === null || directFaceFrac < 0.155 || bottomSpanW <= W * 0.42)) ||
    (ankleTotalWidths.length > 0 && ankleW > 0 && ankleW <= Math.max(prelimMidW, prelimShoulderW) * 0.68);
  const estHeadToSubj = effHeadFrameRatio * (H / Math.max(1, effSubjH));
  const bottomToFrameRatio = bottomSpanW / Math.max(1, W);
  const bottomCroppedWide =
    touchesBottom &&
    !hasLegSplit &&
    !hasAnkleTaper &&
    (bottomToFrameRatio >= 0.45 || (bottomW >= prelimShoulderW * 1.15 && bottomW >= headWidthPx * 2.5));

  const hasStrongFullBodyHead =
    (directFaceFrac !== null
      ? directFaceFrac <= 0.155 && (faceChinRelToSubj === null || faceChinRelToSubj <= 0.24)
      : effHeadFrameRatio <= 0.165 || (isGrayscale && (hasAnkleTaper || (aspectSubj >= 3.6 && bottomToFrameRatio <= 0.45)) && effHeadFrameRatio <= 0.21)) &&
    spansFullVertical &&
    !bottomCroppedWide;

  const hasLargeFaceNonFullBody =
    !touchesBottom && directFaceFrac !== null && directFaceFrac >= 0.205;
  const hasUpperBodyHeadScale =
    touchesBottom &&
    ((faceChinRelToSubj !== null && faceChinRelToSubj >= 0.29) || effHeadFrameRatio >= 0.20);

  if (hasStrongFullBodyHead && !hasUpperBodyHeadScale && !hasLargeFaceNonFullBody) {
    framing = 'full_body';
  } else if (hasLargeFaceNonFullBody) {
    framing = directFaceFrac >= 0.265 ? 'upper_body' : 'three_quarter_body';
    unknowns.push('lower_legs_cropped');
  } else if (bottomCroppedWide || touchesBottom) {
    if (
      hasUpperBodyHeadScale ||
      (bottomCroppedWide && (estHeadToSubj >= 0.24 || bottomW >= prelimShoulderW * 1.08 || aspectSubj < 2.25)) ||
      (headVisFrac >= 0.21 && !hasLegSplit && !hasAnkleTaper && effHeadFrameRatio >= 0.16)
    ) {
      framing = 'upper_body';
      unknowns.push('lower_legs_cropped');
    } else if (
      bottomCroppedWide ||
      effHeadFrameRatio >= 0.165 ||
      (faceChinRelToSubj !== null && faceChinRelToSubj >= 0.24) ||
      headVisFrac >= 0.175 ||
      (!hasLegSplit && !hasAnkleTaper && bottomSpanW > prelimMidW * 0.92 && (directFaceFrac === null || directFaceFrac >= 0.14))
    ) {
      framing = 'three_quarter_body';
      unknowns.push('lower_legs_cropped');
    }
  } else if (effHeadFrameRatio >= 0.21 && estHeadToSubj >= 0.24 && !hasLegSplit && !hasAnkleTaper) {
    framing = 'upper_body';
    unknowns.push('lower_legs_cropped');
  }

  // Map cropped vertical coordinates onto estimated full-body coordinate scale [0..1]
  // Full body: scaleFactor = 1.0 (tFull = t)
  // Three-quarter body (crown to knee/mid-calf): visible span ≈ 0.76 of full height
  // Upper body (crown to waist/hip): visible span ≈ 0.50 of full height
  let fullSpanScale = 1.0;
  if (framing === 'three_quarter_body') fullSpanScale = 0.76;
  if (framing === 'upper_body') fullSpanScale = 0.50;

  const estFullHeightPx = subjH / fullSpanScale;

  // Locate head / chin inflection using full-body normalized tFull = dy / estFullHeightPx
  const headRowWidths = [];
  let chinT = 0.135;
  let chinMinW = Infinity;
  for (let dy = 0; dy < subjH; dy++) {
    const tFull = dy / estFullHeightPx;
    const row = rawRows[dy];
    if (!row.centerSeg) continue;
    if (tFull >= 0.025 && tFull <= 0.105 && row.centerSeg.width >= 4) {
      headRowWidths.push(row.centerSeg.width);
    }
    if (tFull >= 0.112 && tFull <= 0.165) {
      if (row.centerSeg.width < chinMinW) {
        chinMinW = row.centerSeg.width;
        chinT = tFull;
      }
    }
  }
  const headMaxW = headRowWidths.length > 0 ? percentile(headRowWidths, 0.75) : headWidthPx;
  const rawMeasuredHeadRatio = clamp(
    faceChinRelToSubj !== null && framing === 'full_body'
      ? (chinT * 0.45 + clamp(faceChinRelToSubj, 0.12, 0.16) * 0.55)
      : chinT + 0.005,
    0.124,
    0.155
  );

  // Compute local upper-torso centerline (tFull in [0.18, 0.40] avoids hip-level background artifacts;
  // only count segments that span xCenter so hollow dark-on-dark outlines never pull torsoXCenter off-axis)
  const prelimTorsoCenters = [];
  for (let dy = 0; dy < subjH; dy++) {
    const tFull = dy / estFullHeightPx;
    if (tFull < 0.18 || tFull > 0.40) continue;
    const r = rawRows[dy];
    if (r?.centerSeg && r.centerSeg.width >= 6 && xCenter >= r.centerSeg.start && xCenter <= r.centerSeg.end) {
      prelimTorsoCenters.push(r.centerSeg.center);
    }
  }
  const rawTorsoCenter = prelimTorsoCenters.length >= 4 ? median(prelimTorsoCenters) : xCenter;
  const torsoXCenter = clamp(rawTorsoCenter, xCenter - W * 0.08, xCenter + W * 0.08);
  const xPoseRef = faceAnchor?.found ? faceAnchor.cx : xCenter;
  const prelimCenterDrift =
    prelimTorsoCenters.length > 0
      ? Math.abs(rawTorsoCenter - xPoseRef) / Math.max(1, prelimShoulderW)
      : 0;
  const isThreeQuarterPrelim = framing !== 'upper_body' && prelimCenterDrift > 0.13;

  // Measure shoulders (tFull in [0.174, 0.228] acromion/deltoid peak; shifted slightly on cropped framings)
  let shoulderSamples = [];
  const measureShoulderSpanRow = (dy) => {
    const y = yMin + dy;
    const m = measureRowTorsoSpan(mask, labData, W, y, torsoXCenter, estFullHeightPx * 0.155, {
      triggerWidthMult: 2.08,
      minGrad: 11.5,
      minKeepMult: 1.38,
      rgba,
      isGrayscale,
      stripBareArms: false,
      allowAsymTrim: framing === 'full_body' && !isThreeQuarterPrelim,
    });
    if (!m) return null;
    // Bridge narrow hair/collar splits near torsoXCenter (or hollow dark-on-dark shoulder outlines where center seg is tiny);
    // never bridge a wide background gap to a separated arm when a full central torso segment already exists.
    const nearSegs = (rawRows[dy]?.segs || [])
      .filter((s) => s.width >= 4 && Math.abs(s.center - torsoXCenter) <= estFullHeightPx * 0.145)
      .sort((a, b) => a.start - b.start);
    if (nearSegs.length >= 2) {
      let maxInternalGap = 0;
      for (let i = 1; i < nearSegs.length; i++) {
        maxInternalGap = Math.max(maxInternalGap, nearSegs[i].start - nearSegs[i - 1].end - 1);
      }
      const maxAllowedGap = framing === 'upper_body' ? 10 : 5;
      if (maxInternalGap <= maxAllowedGap || m.width < headMaxW * 1.15) {
        const spanL = nearSegs[0].start;
        const spanR = nearSegs[nearSegs.length - 1].end;
        const bridgedW = spanR - spanL + 1;
        if (bridgedW > m.width && bridgedW <= estFullHeightPx * 0.29) {
          return bridgedW;
        }
      }
    }
    return m.width;
  };
  const shTMin = framing === 'three_quarter_body' ? 0.195 : 0.174;
  const shTMax = framing === 'three_quarter_body' ? 0.255 : 0.228;
  for (let dy = 0; dy < subjH; dy++) {
    const tFull = dy / estFullHeightPx;
    if (tFull < shTMin || tFull > shTMax) continue;
    const sw = measureShoulderSpanRow(dy);
    if (sw && sw > headMaxW * 1.15) {
      shoulderSamples.push(sw);
    }
  }
  if (framing === 'upper_body' && (shoulderSamples.length < 3 || percentile(shoulderSamples, 0.60) < headMaxW * 1.48)) {
    const lowerShoulderSamples = [];
    for (let dy = 0; dy < subjH; dy++) {
      const tFull = dy / estFullHeightPx;
      if (tFull < 0.225 || tFull > 0.295) continue;
      const sw = measureShoulderSpanRow(dy);
      if (sw && sw > headMaxW * 1.35) {
        lowerShoulderSamples.push(sw);
      }
    }
    if (lowerShoulderSamples.length >= 3) {
      shoulderSamples = lowerShoulderSamples;
    }
  }

  // Robust multi-column shoulder slope probe across outer clavicle/acromion +/- [0.28..0.43] * shoulderW
  // Requires >= 2 consecutive foreground pixels vertically (handles thin outlines too) and excludes cascading hair at temple height (t=0.08)
  const rawShoulderW = percentile(shoulderSamples, 0.62) || prelimShoulderW;
  const shoulderLeftYs = [];
  const shoulderRightYs = [];
  const probeFracs = [0.28, 0.33, 0.38, 0.43];
  const minProbeDy = Math.floor(estFullHeightPx * 0.125);
  const maxProbeDy = Math.min(subjH - 2, Math.floor(estFullHeightPx * 0.28));
  const hairCheckY = clamp(yMin + Math.floor(estFullHeightPx * 0.08), 0, H - 1);
  for (const offsetSign of [-1, 1]) {
    for (const frac of probeFracs) {
      const px = clamp(Math.round(torsoXCenter + offsetSign * rawShoulderW * frac), 0, W - 1);
      if (mask[hairCheckY * W + px]) continue;
      for (let dy = minProbeDy; dy <= maxProbeDy; dy++) {
        const y0 = yMin + dy;
        if (mask[y0 * W + px]) {
          if (offsetSign < 0) shoulderLeftYs.push(dy);
          else shoulderRightYs.push(dy);
          break;
        }
      }
    }
  }

  let shoulderTiltDeg = 0;
  if (shoulderLeftYs.length >= 2 && shoulderRightYs.length >= 2 && rawShoulderW > 8) {
    const dyTilt = median(shoulderRightYs) - median(shoulderLeftYs);
    const rawTilt = (Math.atan2(dyTilt, rawShoulderW * 0.70) * 180) / Math.PI;
    // Deadzone removes subtle 1-2px noise on straight-standing portraits; gentle damping keeps contrapposto smooth
    shoulderTiltDeg = Math.abs(rawTilt) < 1.9 ? 0 : clamp(rawTilt * 0.72, -2.8, 2.8);
  }

  // Reference half-width for arm-separation seam detector
  const refTorsoHalfW = rawShoulderW * 0.45;

  // Measure chest (tFull in [0.24, 0.33]), waist ([0.34, 0.455]), hips ([0.48, 0.575])
  const chestSamples = [];
  const waistSamples = [];
  const hipSamples = [];
  const thighSamples = [];
  const twoLegSpanSamples = [];
  const lowerLegSpanSamples = [];
  let armGapDetected = false;
  const maxThighSegDist = Math.max(rawShoulderW * 0.68, estFullHeightPx * 0.16);
  const allowFullBodyAsym = framing === 'full_body' && !isThreeQuarterPrelim;

  for (let dy = 0; dy < subjH; dy++) {
    const tFull = dy / estFullHeightPx;
    const y = yMin + dy;
    const seamOpts =
      tFull >= 0.24 && tFull <= 0.33
        ? {
            triggerWidthMult: 2.30,
            minSearchMult: 0.74,
            maxSearchMult: 1.08,
            minGrad: 13.0,
            minKeepMult: 1.50,
            rgba,
            isGrayscale,
            stripBareArms: tFull >= 0.30,
            allowAsymTrim: allowFullBodyAsym,
          }
        : tFull >= 0.34 && tFull <= 0.455
          ? {
              triggerWidthMult: 2.18,
              minSearchMult: 0.68,
              maxSearchMult: 1.08,
              minGrad: 10.0,
              minKeepMult: 1.24,
              rgba,
              isGrayscale,
              stripBareArms: true,
              allowAsymTrim: allowFullBodyAsym,
            }
          : {
              triggerWidthMult: 2.18,
              minSearchMult: 0.68,
              maxSearchMult: 1.08,
              minGrad: 10.5,
              minKeepMult: 1.26,
              rgba,
              isGrayscale,
              stripBareArms: true,
              allowAsymTrim: allowFullBodyAsym,
            };
    const m = measureRowTorsoSpan(mask, labData, W, y, torsoXCenter, refTorsoHalfW, seamOpts);
    if (!m) continue;
    if (tFull >= 0.25 && tFull <= 0.52) {
      const torsoArmSegs = rawRows[dy].segs.filter(
        (s) => s.width >= 5 && Math.abs(s.center - torsoXCenter) <= rawShoulderW * 1.1
      );
      if (torsoArmSegs.length >= 2) {
        armGapDetected = true;
      }
    }

    if (tFull >= 0.24 && tFull <= 0.33) {
      chestSamples.push(m.width);
    } else if (tFull >= 0.34 && tFull <= 0.455) {
      // Bridge narrow 1-5px dark garment folds inside waist envelope when cropped or low-contrast
      const waistSegs = rawRows[dy].segs.filter(
        (s) => s.width >= 4 && Math.abs(s.center - torsoXCenter) <= Math.max(rawShoulderW * 0.68, estFullHeightPx * 0.16)
      );
      if (waistSegs.length >= 2 && framing !== 'full_body') {
        const spanL = Math.min(...waistSegs.map((s) => s.start));
        const spanR = Math.max(...waistSegs.map((s) => s.end));
        if (spanR - spanL + 1 <= estFullHeightPx * 0.28) {
          waistSamples.push(spanR - spanL + 1);
          continue;
        }
      }
      waistSamples.push(m.width);
    } else if (tFull >= 0.48 && tFull <= 0.575) {
      // If dark garment fold created a 1-4px split inside hip envelope, measure combined adjacent hip span
      const hipSegs = rawRows[dy].segs.filter(
        (s) => s.width >= 4 && Math.abs(s.center - torsoXCenter) <= Math.max(rawShoulderW * 0.72, estFullHeightPx * 0.17)
      );
      if (hipSegs.length >= 2 && framing !== 'full_body') {
        const spanL = Math.min(...hipSegs.map((s) => s.start));
        const spanR = Math.max(...hipSegs.map((s) => s.end));
        if (spanR - spanL + 1 <= estFullHeightPx * 0.30) {
          hipSamples.push(spanR - spanL + 1);
          continue;
        }
      }
      hipSamples.push(m.width);
    } else if (tFull >= 0.58 && tFull <= 0.90) {
      const segs = rawRows[dy].segs.filter(
        (s) => s.width >= 3 && Math.abs(s.center - torsoXCenter) <= maxThighSegDist
      );
      if (segs.length >= 2) {
        if (tFull <= 0.70) {
          const legW = Math.max(...segs.map((s) => s.width));
          thighSamples.push(legW);
        }
        const spanSum = segs.reduce((s, g) => s + g.width, 0);
        twoLegSpanSamples.push(spanSum);
        if (tFull >= 0.80) lowerLegSpanSamples.push(spanSum);
      } else if (segs.length === 1) {
        if (tFull <= 0.70) {
          thighSamples.push(segs[0].width * 0.45);
          twoLegSpanSamples.push(segs[0].width);
        } else if (tFull >= 0.80) {
          lowerLegSpanSamples.push(segs[0].width);
        }
      }
    }
  }

  const chestW = median(chestSamples) || rawShoulderW * 0.84;
  // Measure inner-torso natural waist pinch (28th percentile across [0.34..0.455] captures true waist taper cleanly)
  let rawWaistW = waistSamples.length > 0 ? percentile(waistSamples, 0.28) : chestW * 0.82;
  if (rawWaistW > chestW * 1.04) {
    const tighterWaists = [];
    const chestHalfW = chestW * 0.5;
    for (let dy = 0; dy < subjH; dy++) {
      const tFull = dy / estFullHeightPx;
      if (tFull < 0.34 || tFull > 0.455) continue;
      const mTight = measureRowTorsoSpan(mask, labData, W, yMin + dy, torsoXCenter, chestHalfW * 0.92, {
        minGrad: 10.0,
        minKeepMult: 1.22,
        rgba,
        isGrayscale,
        stripBareArms: true,
        allowAsymTrim: allowFullBodyAsym,
      });
      if (mTight) tighterWaists.push(Math.min(mTight.width, chestW * 0.96));
    }
    if (tighterWaists.length > 0) {
      rawWaistW = percentile(tighterWaists, 0.30);
    }
  }
  const rawHipW = hipSamples.length > 0 ? percentile(hipSamples, 0.60) : chestW * 0.94;
  const thighW = thighSamples.length > 0 ? median(thighSamples) : rawHipW * 0.45;
  const twoLegSpanW = twoLegSpanSamples.length > 0 ? median(twoLegSpanSamples) : 0;
  const lowerLegSpanW = lowerLegSpanSamples.length > 0 ? median(lowerLegSpanSamples) : 0;

  // Detect crotch/pelvis split tFull in [0.49, 0.62]
  let pelvisT = 0.525;
  if (hasLegSplit) {
    for (let dy = Math.floor(estFullHeightPx * 0.48); dy < Math.min(subjH, Math.floor(estFullHeightPx * 0.64)); dy++) {
      const r = rawRows[dy];
      if (r && r.segs.length >= 2) {
        const leftLeg = r.segs.find((s) => s.center < torsoXCenter && s.width >= 3);
        const rightLeg = r.segs.find((s) => s.center > torsoXCenter && s.width >= 3);
        if (leftLeg && rightLeg) {
          pelvisT = dy / estFullHeightPx;
          break;
        }
      }
    }
  }

  let shoulderWidthRatio = clamp(rawShoulderW / estFullHeightPx, 0.202, 0.294);
  let chestWidthRatio = clamp(
    chestW / estFullHeightPx,
    Math.max(0.165, shoulderWidthRatio * 0.79),
    Math.min(0.262, shoulderWidthRatio * 0.95)
  );
  // Prevent yellow/bright stage glare or wavy hair from inflating slim shoulders past chest coherence
  if (chestWidthRatio <= 0.195 && !armGapDetected) {
    shoulderWidthRatio = Math.min(shoulderWidthRatio, Math.max(0.242, chestWidthRatio * 1.32));
    chestWidthRatio = clamp(
      chestWidthRatio,
      Math.max(0.165, shoulderWidthRatio * 0.79),
      Math.min(0.262, shoulderWidthRatio * 0.95)
    );
  }
  // Chest cannot bulge wider than shoulders on normal/average frames
  if (chestWidthRatio > shoulderWidthRatio * 0.95 && rawHipW <= rawShoulderW * 1.12) {
    chestWidthRatio = clamp(shoulderWidthRatio * 0.93, 0.165, 0.262);
  }

  // Enforce anatomical continuity without flattening genuine hourglass/pear hip curves
  const minWaistFromChest =
    framing !== 'full_body' && chestWidthRatio >= 0.235
      ? chestWidthRatio * 0.80
      : armGapDetected
        ? chestWidthRatio * 0.64
        : chestWidthRatio * 0.70;
  const maxWaistFromChest =
    chestWidthRatio <= 0.235
      ? chestWidthRatio * 0.96
      : Math.min(chestWidthRatio * 0.98, shoulderWidthRatio * 0.94);
  let waistWidthRatio = clamp(
    rawWaistW / estFullHeightPx,
    Math.max(0.138, minWaistFromChest),
    Math.min(0.248, maxWaistFromChest, shoulderWidthRatio * 0.94)
  );
  // Upper-body crops often end right across cropped jacket hems/elbows: extrapolate proportional waist/hips
  const upperBodyBottomFlare =
    framing === 'upper_body' &&
    (hipSamples.length === 0 || rawHipW > chestW * 1.12 || rawWaistW > chestW * 1.05);
  if (upperBodyBottomFlare) {
    waistWidthRatio = clamp(Math.min(waistWidthRatio, chestWidthRatio * 0.88), 0.155, 0.215);
  }

  // Prevent flared A-line skirts/dresses (wide skirt over slim lower legs/ankles with no thigh split) from inflating hipWidthRatio
  const lowestAnkleRows = rawRows.filter((r) => r.t >= 0.87 && r.t <= 0.96 && r.segs.length > 0);
  const lowestAnkleW =
    lowestAnkleRows.length > 0
      ? percentile(lowestAnkleRows.map((r) => r.segs.reduce((s, seg) => s + seg.width, 0)), 0.4)
      : Infinity;
  const minLowerAnkleW = Math.min(
    lowerLegSpanW > 0 ? lowerLegSpanW : Infinity,
    bottomW > 0 ? bottomW : Infinity,
    lowestAnkleW
  );
  const petiteUpperWithWideSkirt =
    chestWidthRatio <= 0.185 &&
    waistWidthRatio <= 0.165 &&
    rawHipW > Math.min(rawShoulderW * 1.04, chestW * 1.28);
  const flaredSkirtOverSlimAnkles =
    framing === 'full_body' &&
    !hasMidThighSplit &&
    ((Number.isFinite(minLowerAnkleW) &&
      minLowerAnkleW <= rawHipW * (petiteUpperWithWideSkirt ? 0.72 : 0.64) &&
      rawHipW > Math.min(rawShoulderW * 1.04, chestW * 1.28) &&
      waistWidthRatio <= 0.180) ||
      (!hasLegSplit && bottomW > 0 && bottomW <= rawShoulderW * 0.60 && rawHipW > rawShoulderW * 1.15));
  const maxHipFromShoulder = flaredSkirtOverSlimAnkles
    ? (petiteUpperWithWideSkirt ? Math.min(shoulderWidthRatio * 1.00, chestWidthRatio * 1.18) : shoulderWidthRatio * 1.03)
    : armGapDetected
      ? shoulderWidthRatio * 1.28
      : shoulderWidthRatio * 1.18;
  let hipWidthRatio = upperBodyBottomFlare
    ? clamp(chestWidthRatio * 0.98, Math.max(0.185, waistWidthRatio * 1.06), Math.max(chestWidthRatio * 1.04, shoulderWidthRatio * 0.96))
    : clamp(
        rawHipW / estFullHeightPx,
        Math.max(0.178, waistWidthRatio * 0.94, chestWidthRatio * 0.78),
        Math.min(armGapDetected && !flaredSkirtOverSlimAnkles ? 0.288 : 0.272, maxHipFromShoulder)
      );
  // If hands-in-pockets / jacket hem inflated waist above narrow trouser hips on a full-body subject, re-align waist & hips
  if (
    waistWidthRatio >= hipWidthRatio * 0.96 &&
    framing === 'full_body' &&
    chestWidthRatio <= 0.228 &&
    shoulderWidthRatio <= 0.255
  ) {
    hipWidthRatio = clamp(Math.max(hipWidthRatio, shoulderWidthRatio * 0.88), 0.190, 0.255);
    waistWidthRatio = clamp(Math.min(waistWidthRatio, hipWidthRatio * 0.87, chestWidthRatio * 0.89), 0.155, 0.215);
  }
  // If raw hip was severely occluded (e.g., dark pants on dark floor), re-align waist within plausible bounds
  if (hipWidthRatio < waistWidthRatio * 0.94 && !armGapDetected) {
    waistWidthRatio = clamp(Math.min(waistWidthRatio, hipWidthRatio * 0.98), 0.14, 0.242);
  }
  // On cropped 3/4 heavy torsos where lower hip hem is partially cropped/occluded, keep hips smooth with waist
  if (framing === 'three_quarter_body' && waistWidthRatio >= 0.215 && hipWidthRatio < waistWidthRatio * 1.04) {
    hipWidthRatio = clamp(Math.max(hipWidthRatio, waistWidthRatio * 1.06), 0.220, 0.272);
  }
  // Prevent unnatural corset over-pinching when hip is wide and jacket lapels pinched chest/waist
  if (!flaredSkirtOverSlimAnkles && hipWidthRatio >= 0.215 && waistWidthRatio < hipWidthRatio * 0.70) {
    waistWidthRatio = clamp(hipWidthRatio * 0.70, 0.145, chestWidthRatio * 0.95);
  }
  const thighMaxCoherent = clamp(hipWidthRatio * 0.52, 0.085, 0.142);
  const rawThighRatio =
    upperBodyBottomFlare
      ? hipWidthRatio * 0.46
      : flaredSkirtOverSlimAnkles && lowerLegSpanW > 0
        ? (lowerLegSpanW * 0.50) / estFullHeightPx
        : thighW / estFullHeightPx;
  let thighWidthRatio = clamp(rawThighRatio, 0.062, thighMaxCoherent);

  // Detect asymmetry / 3/4 pose from shoulder tilt, left-vs-right arm asymmetry & torso centroid offset
  const torsoCenters = [];
  for (let dy = 0; dy < subjH; dy++) {
    const r = rawRows[dy];
    if (r.t < 0.25 || r.t > 0.55) continue;
    const nearSegs = r.segs.filter(
      (s) => s.width >= 4 && Math.abs(s.center - xCenter) <= Math.max(rawShoulderW * 0.72, estFullHeightPx * 0.16)
    );
    if (nearSegs.length >= 2 && framing !== 'full_body') {
      const spanL = Math.min(...nearSegs.map((s) => s.start));
      const spanR = Math.max(...nearSegs.map((s) => s.end));
      torsoCenters.push((spanL + spanR) / 2);
    } else if (r.centerSeg) {
      torsoCenters.push(r.centerSeg.center);
    }
  }
  const centerDrift = torsoCenters.length > 0 ? Math.abs(median(torsoCenters) - xPoseRef) / Math.max(1, rawShoulderW) : 0;

  const leftReaches = [];
  const rightReaches = [];
  for (let dy = 0; dy < subjH; dy++) {
    const tFull = dy / estFullHeightPx;
    if (tFull < 0.24 || tFull > 0.50) continue;
    const cSeg = rawRows[dy].centerSeg;
    if (!cSeg) continue;
    const nearSegs = rawRows[dy].segs.filter(
      (s) =>
        s.width >= 6 &&
        Math.abs(s.center - xPoseRef) <= rawShoulderW * 1.15 &&
        s.start <= cSeg.end + 10 &&
        s.end >= cSeg.start - 10
    );
    if (nearSegs.length === 0) continue;
    const minL = Math.min(...nearSegs.map((s) => s.start));
    const maxR = Math.max(...nearSegs.map((s) => s.end));
    leftReaches.push(Math.max(0, xPoseRef - minL));
    rightReaches.push(Math.max(0, maxR - xPoseRef));
  }
  const armAsymRatio =
    leftReaches.length > 0
      ? Math.abs(median(leftReaches) - median(rightReaches)) / Math.max(1, rawShoulderW)
      : 0;

  let poseType = 'front_standing';
  let facingAngleDeg = 0;
  if (framing === 'upper_body') {
    poseType = 'upper_body_only';
  } else if (centerDrift > 0.12) {
    poseType = 'three_quarter';
    facingAngleDeg = Math.round(clamp(centerDrift * 95, 10, 35));
  } else if (armAsymRatio >= 0.18 || (Math.abs(shoulderTiltDeg) >= 2.2 && armAsymRatio >= 0.12)) {
    poseType = 'relaxed_asymmetric';
  }

  // Physical geometric foreshortening compensation for full-body 3/4 turned poses whose 2D horizontal widths are compressed by cos(theta)
  if (poseType === 'three_quarter' && framing === 'full_body' && shoulderWidthRatio < 0.232 && facingAngleDeg >= 12) {
    const foreshortenBoost = clamp(1 / Math.max(0.78, Math.cos((facingAngleDeg * 0.88 * Math.PI) / 180)), 1.04, 1.24);
    shoulderWidthRatio = clamp(shoulderWidthRatio * foreshortenBoost, 0.205, 0.282);
    chestWidthRatio = clamp(chestWidthRatio * foreshortenBoost, shoulderWidthRatio * 0.79, shoulderWidthRatio * 0.94);
    waistWidthRatio = clamp(waistWidthRatio * foreshortenBoost, 0.142, chestWidthRatio * 0.94);
    hipWidthRatio = clamp(hipWidthRatio * foreshortenBoost, 0.182, 0.268);
    thighWidthRatio = clamp(thighWidthRatio * foreshortenBoost, 0.068, hipWidthRatio * 0.52);
  }

  // Enforce realistic human cranial canon (~1/7.0..1/7.8 of stature); never shrink into a pinhead on wider torsos
  const minHeadForTorso = clamp(0.128 + Math.max(0, shoulderWidthRatio - 0.24) * 0.16, 0.128, 0.140);
  const headHeightRatio = clamp(rawMeasuredHeadRatio, minHeadForTorso, 0.145);

  const neckBaseT = clamp(headHeightRatio + 0.033, 0.162, 0.180);
  const torsoLengthRatio = clamp(pelvisT - neckBaseT, 0.285, 0.355);
  const legLengthRatio = clamp(0.97 - pelvisT, 0.39, 0.52);
  const armLengthRatio = clamp(torsoLengthRatio * 1.06, 0.30, 0.385);

  const shoulderToHipRatio = shoulderWidthRatio / Math.max(0.01, hipWidthRatio);
  const waistToHipRatio = waistWidthRatio / Math.max(0.01, hipWidthRatio);
  const silhouetteAspectRatio = clamp(
    Math.max(shoulderWidthRatio, hipWidthRatio) * 1.18,
    0.20,
    0.48
  );

  // Classify body type using clean, disjoint anthropometric proportion boundaries
  const shoulderToWaistRatio = shoulderWidthRatio / Math.max(0.01, waistWidthRatio);
  let bodyType = 'average';
  if (
    shoulderToHipRatio <= 0.93 &&
    hipWidthRatio > shoulderWidthRatio &&
    waistToHipRatio <= 0.86 &&
    waistWidthRatio <= 0.208
  ) {
    bodyType = 'pear';
  } else if (
    chestWidthRatio <= 0.215 &&
    waistWidthRatio <= 0.178 &&
    hipWidthRatio <= 0.215 &&
    shoulderWidthRatio <= 0.248
  ) {
    bodyType = 'ectomorph';
  } else if (
    waistToHipRatio <= 0.79 &&
    Math.abs(shoulderToHipRatio - 1.02) <= 0.14 &&
    hipWidthRatio >= 0.208 &&
    (armGapDetected || shoulderWidthRatio <= 0.295)
  ) {
    bodyType = 'hourglass';
  } else if (
    shoulderToHipRatio <= 0.96 &&
    hipWidthRatio > shoulderWidthRatio &&
    waistToHipRatio <= 0.86 &&
    waistWidthRatio <= 0.208
  ) {
    bodyType = 'pear';
  } else if (
    (waistToHipRatio >= 0.96 && waistWidthRatio >= 0.212 && chestWidthRatio >= 0.230) ||
    (framing !== 'full_body' && waistToHipRatio >= 0.90 && waistWidthRatio >= 0.215 && chestWidthRatio >= 0.240)
  ) {
    // Broad heavy/apple torso (waist >= 0.96*hips, or >= 0.90*hips on cropped heavy torso) is endomorph, never V-taper mesomorph
    bodyType = 'endomorph';
  } else if (
    shoulderToHipRatio >= 1.17 &&
    shoulderToWaistRatio >= 1.24 &&
    shoulderWidthRatio >= 0.250 &&
    chestWidthRatio >= 0.195
  ) {
    bodyType = 'mesomorph';
  } else if (
    (waistToHipRatio >= 0.92 && waistWidthRatio >= 0.195 && framing !== 'full_body' && shoulderToWaistRatio <= 1.34) ||
    (waistToHipRatio >= 0.88 && waistWidthRatio >= 0.196 && chestWidthRatio >= 0.225 && shoulderToHipRatio < 1.17) ||
    (waistWidthRatio >= 0.212 && chestWidthRatio >= 0.225 && waistToHipRatio >= 0.82 && shoulderToHipRatio < 1.17)
  ) {
    bodyType = 'endomorph';
  } else if (
    shoulderToHipRatio >= 1.10 &&
    shoulderToWaistRatio >= 1.24 &&
    shoulderWidthRatio >= 0.248 &&
    chestWidthRatio >= 0.205 &&
    waistToHipRatio < 0.88
  ) {
    bodyType = 'mesomorph';
  }

  if (!armGapDetected && framing === 'full_body' && waistWidthRatio >= chestWidthRatio * 0.98) {
    unknowns.push('arms_close_to_torso_waist_estimated');
  }

  return {
    valid: true,
    framing,
    poseType,
    facingAngleDeg,
    bodyType,
    lightingLuma,
    unknowns,
    headBounds: faceAnchor?.found
      ? {
          yTop: faceAnchor.topY,
          yBot: faceAnchor.botY,
          xCenter: faceAnchor.cx,
          halfW: Math.max(4, (faceAnchor.faceW || headMaxW) * 0.45),
        }
      : {
          yTop: yMin + Math.floor(estFullHeightPx * 0.03),
          yBot: yMin + Math.floor(estFullHeightPx * 0.17),
          xCenter,
          halfW: Math.max(4, headMaxW * 0.45),
        },
    proportions: {
      silhouetteAspectRatio: round4(silhouetteAspectRatio),
      shoulderWidthRatio: round4(shoulderWidthRatio),
      chestWidthRatio: round4(chestWidthRatio),
      waistWidthRatio: round4(waistWidthRatio),
      hipWidthRatio: round4(hipWidthRatio),
      thighWidthRatio: round4(thighWidthRatio),
      headHeightRatio: round4(headHeightRatio),
      torsoLengthRatio: round4(torsoLengthRatio),
      legLengthRatio: round4(legLengthRatio),
      armLengthRatio: round4(armLengthRatio),
      shoulderToHipRatio: round4(shoulderToHipRatio),
      waistToHipRatio: round4(waistToHipRatio),
      shoulderTiltDeg: round1(shoulderTiltDeg),
    },
    confidence: {
      shoulders: shoulderSamples.length >= 3 ? 'high' : 'medium',
      torso: chestSamples.length >= 3 ? 'high' : 'medium',
      waistHips: waistSamples.length >= 3 && hipSamples.length >= 2 && framing !== 'upper_body'
        ? (armGapDetected ? 'high' : 'medium')
        : (framing === 'upper_body' && hipSamples.length === 0 ? 'low' : 'medium'),
      legs: framing === 'full_body' && hasLegSplit ? 'high' : framing === 'full_body' ? 'medium' : 'low',
    },
  };
}

// ─── Skin Tone Extraction ────────────────────────────────────────────────────

function extractSkinAppearance(
  mask,
  rgba,
  labData,
  W,
  H,
  headBounds,
  lightingLuma,
  isGrayscale = false,
  borderClusters = []
) {
  const grayLumas = [];

  if (!headBounds || W < 4 || H < 4) {
    return {
      appearance: {
        skinToneHex: '#D8C8B8',
        skinShadowHex: '#B6A391',
        skinHighlightHex: '#EADFD4',
        undertone: 'neutral',
        lightingLuma,
      },
      skinConfidence: 'low',
    };
  }

  const hSpan = Math.max(8, headBounds.yBot - headBounds.yTop);
  const searchTop = clamp(Math.floor(headBounds.yTop + hSpan * 0.04), 1, H - 2);
  const targetFaceH = clamp(Math.max(hSpan * 0.96, H * 0.10), 10, H * 0.18);
  const searchBot = clamp(Math.ceil(headBounds.yTop + targetFaceH), searchTop, H - 2);
  const sampleHalfW = Math.max(7, Math.min(W * 0.13, headBounds.halfW * 0.85));
  const x0 = clamp(Math.floor(headBounds.xCenter - sampleHalfW), 1, W - 2);
  const x1 = clamp(Math.ceil(headBounds.xCenter + sampleHalfW), x0, W - 2);

  if (isGrayscale) {
    for (let y = searchTop; y <= searchBot; y++) {
      for (let x = x0; x <= x1; x++) {
        const idx = y * W + x;
        if (!mask[idx]) continue;
        const r = rgba[idx * 4];
        const g = rgba[idx * 4 + 1];
        const b = rgba[idx * 4 + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (lum >= 30 && lum <= 230) grayLumas.push(lum);
      }
    }
    if (grayLumas.length >= 12) {
      // Sample upper-lit facial luminance quantile (p72) so hair/dreads/side-shadows don't darken grayscale faces
      const litL = percentile(grayLumas, 0.72);
      const scale = clamp(litL / 172, 0.45, 1.05);
      const r = Math.round(216 * scale);
      const g = Math.round(170 * scale);
      const b = Math.round(145 * scale);
      const palette = deriveSkinShadePalette(r, g, b);
      return {
        appearance: {
          ...palette,
          undertone: 'neutral',
          lightingLuma,
        },
        skinConfidence: 'medium',
      };
    }
    return {
      appearance: {
        skinToneHex: '#D8C8B8',
        skinShadowHex: '#B6A391',
        skinHighlightHex: '#EADFD4',
        undertone: 'neutral',
        lightingLuma,
      },
      skinConfidence: 'low',
    };
  }

  // Exclude background bleed-through while never letting achromatic walls/sky/pavement erase fair skin
  const matchesBorderBackdrop = (L, a, bb) => {
    for (const c of borderClusters) {
      if (c.count < 20) continue;
      if (c.L < 45 && L < 45) continue;
      if (Math.hypot(c.a, c.b) < 10 && a >= 5.5 && bb >= 3.5) continue;
      if (Math.hypot(L - c.L, a - c.a, bb - c.b) < 8.5) return true;
    }
    return false;
  };

  const collectFacialSkinByRow = (relaxed) => {
    const byRow = new Map();
    for (let y = searchTop; y <= searchBot; y++) {
      const rowPts = [];
      for (let x = x0; x <= x1; x++) {
        const idx = y * W + x;
        if (!mask[idx]) continue;
        const r = rgba[idx * 4];
        const g = rgba[idx * 4 + 1];
        const b = rgba[idx * 4 + 2];
        const L = labData[idx * 3];
        const a = labData[idx * 3 + 1];
        const bb = labData[idx * 3 + 2];
        if (matchesBorderBackdrop(L, a, bb)) continue;
        if (L > 94 || L < (relaxed ? 12 : 16)) continue;
        if (a < 3.0 || a > 32 || bb < 2.0 || bb > 36) continue;
        // Reject heavy reddish shadow cast and cool/magenta specular glare on glasses/forehead
        if (!relaxed && L > 45 && r > g * 1.75) continue;
        if (!relaxed && L > 48 && b > g + 3) continue;
        if (L > 68 && bb < 3.5 && a > 12) continue;

        let ok = isFacialSkinPixelYCbCr(r, g, b);
        if (!ok && relaxed) {
          const [ly, lcb, lcr] = rgbToYCbCr(r, g, b);
          ok = ly >= 16 && r >= 22 && lcb >= 76 && lcb <= 130 && lcr >= 130 && lcr <= 165 && r >= g && r > b;
        }
        if (!ok) continue;

        const grad =
          Math.abs(labData[(idx + 1) * 3] - labData[(idx - 1) * 3]) +
          Math.abs(labData[(idx + W) * 3] - labData[(idx - W) * 3]);
        rowPts.push({ r, g, b, L, a, bb, grad });
      }
      if (rowPts.length > 0) byRow.set(y, rowPts);
    }
    return byRow;
  };

  let byRow = collectFacialSkinByRow(false);
  let totalSkinCount = 0;
  for (const arr of byRow.values()) totalSkinCount += arr.length;

  if (totalSkinCount < 12) {
    byRow = collectFacialSkinByRow(true);
    totalSkinCount = 0;
    for (const arr of byRow.values()) totalSkinCount += arr.length;
  }

  if (totalSkinCount < 8) {
    return {
      appearance: {
        skinToneHex: '#D8C8B8',
        skinShadowHex: '#B6A391',
        skinHighlightHex: '#EADFD4',
        undertone: 'neutral',
        lightingLuma,
      },
      skinConfidence: 'low',
    };
  }

  // Locate well-lit central facial skin band (forehead/cheeks) via 3-row sliding window
  // so brown hair bangs, dark eyebrows, beard, and under-chin shadows are excluded cleanly.
  const ys = [...byRow.keys()].sort((a, b) => a - b);
  const rowP80L = new Map();
  for (const y of ys) {
    const arr = byRow.get(y);
    const ls = arr.map((p) => p.L).sort((a, b) => a - b);
    rowP80L.set(y, ls[clamp(Math.floor((ls.length - 1) * 0.80), 0, ls.length - 1)]);
  }
  let peakBandL = 0;
  for (let i = 0; i < ys.length; i++) {
    let sumL = 0;
    let cnt = 0;
    let wRows = 0;
    for (let j = i; j < ys.length && ys[j] <= ys[i] + 2; j++) {
      const arr = byRow.get(ys[j]);
      if (arr.length >= 3) {
        sumL += rowP80L.get(ys[j]) * arr.length;
        cnt += arr.length;
        wRows++;
      }
    }
    if (wRows >= 2 && cnt >= 8) {
      const avgL = sumL / cnt;
      if (avgL > peakBandL) peakBandL = avgL;
    }
  }

  let pts = [];
  for (const y of ys) {
    if (peakBandL > 0 && rowP80L.get(y) < peakBandL - 9.5) continue;
    pts.push(...byRow.get(y));
  }
  if (pts.length < 12) {
    pts = [];
    for (const y of ys) {
      if (peakBandL > 0 && rowP80L.get(y) < peakBandL - 16) continue;
      pts.push(...byRow.get(y));
    }
  }
  if (pts.length < 10) {
    pts = [];
    for (const arr of byRow.values()) pts.push(...arr);
  }

  // Prefer low-gradient smooth skin patches (rejects hair strands, eyebrow edges, glasses rims, stubble)
  const smooth = pts.filter((p) => p.grad < 22);
  const pool = smooth.length >= 12 ? smooth : pts;
  pool.sort((a, b) => a.L - b.L);

  // Sample well-lit upper-luminance quantile [65%..80%] of isolated facial skin
  const loIdx = Math.floor(pool.length * 0.65);
  const hiIdx = Math.max(loIdx + 1, Math.ceil(pool.length * 0.80));
  const band = pool.slice(loIdx, hiIdx);
  let r = Math.round(band.reduce((s, p) => s + p.r, 0) / band.length);
  let g = Math.round(band.reduce((s, p) => s + p.g, 0) / band.length);
  let b = Math.round(band.reduce((s, p) => s + p.b, 0) / band.length);
  // Natural studio skin white-balance guard: human skin never has B > G (magenta color-grade cast)
  if (b > g - 2) {
    b = Math.max(0, g - 3);
  }

  const warmDelta = r - b;
  const rgDiff = r - g;
  let undertone = 'neutral';
  if (warmDelta >= 38 && rgDiff <= 38) undertone = 'warm';
  else if (warmDelta <= 26 || rgDiff > 42) undertone = 'cool';

  const palette = deriveSkinShadePalette(r, g, b);
  return {
    appearance: {
      ...palette,
      undertone,
      lightingLuma,
    },
    skinConfidence: totalSkinCount >= 30 ? 'high' : 'medium',
  };
}

// ─── Landmarks & Measurements Mapping ────────────────────────────────────────

/**
 * Map normalized proportions onto centered studio 768x1024 mannequin landmarks.
 * Canvas height occupied by figure: y ∈ [0.06, 0.95] (total figure span = 0.89 of canvas H).
 */
export function buildLandmarksFromProportions(proportions, canvasW = CANVAS_WIDTH, canvasH = CANVAS_HEIGHT) {
  const aspectCanvas = canvasW / canvasH; // 0.75
  const figH = 0.89;
  const yTop = 0.06;
  const cx = 0.5;

  // Width in normalized canvas X = (ratio * figH) / aspectCanvas
  const toHalfX = (widthRatio) => clamp((widthRatio * figH) / (2 * aspectCanvas), 0.03, 0.42);

  const headH = clamp(proportions.headHeightRatio, 0.125, 0.15) * figH;
  const torsoH = proportions.torsoLengthRatio * figH;
  const legH = proportions.legLengthRatio * figH;

  const crownY = yTop;
  const chinY = crownY + headH;
  const neckBaseY = chinY + 0.032 * figH;

  const tiltRad = (clamp(proportions.shoulderTiltDeg || 0, -4.5, 4.5) * Math.PI) / 180;
  const shoulderHalfX = toHalfX(proportions.shoulderWidthRatio);
  const shoulderCenterY = neckBaseY + 0.024 * figH;
  // Positive tilt means right shoulder is lower (larger y); strictly bounded so total |rY - lY| <= 0.011
  const shoulderDy = clamp(Math.sin(tiltRad) * shoulderHalfX * aspectCanvas, -0.0055, 0.0055);

  const leftShoulder = { x: round4(cx - shoulderHalfX), y: round4(shoulderCenterY - shoulderDy) };
  const rightShoulder = { x: round4(cx + shoulderHalfX), y: round4(shoulderCenterY + shoulderDy) };

  const chestCenterY = shoulderCenterY + torsoH * 0.30;
  const waistHalfX = toHalfX(proportions.waistWidthRatio);
  const waistY = neckBaseY + torsoH * 0.66;

  const hipHalfX = toHalfX(proportions.hipWidthRatio);
  const hipY = neckBaseY + torsoH * 0.94;
  const pelvisY = clamp(neckBaseY + torsoH, 0.44, 0.62);

  // Arms hang cleanly close beside torso so sleeves envelop shoulders & upper arms naturally
  const armSpanX = Math.max(shoulderHalfX + 0.006, hipHalfX + 0.014);
  const elbowY = shoulderCenterY + proportions.armLengthRatio * figH * 0.48;
  const wristY = shoulderCenterY + proportions.armLengthRatio * figH * 0.95;

  // Legs aligned under hips with natural stance
  const hipLegX = hipHalfX * 0.52;
  const kneeY = pelvisY + legH * 0.48;
  const ankleY = clamp(pelvisY + legH * 0.92, 0.78, 0.925);
  const footY = clamp(ankleY + 0.032, 0.82, 0.955);

  return {
    crown: { x: cx, y: round4(crownY) },
    chin: { x: cx, y: round4(chinY) },
    neckBase: { x: cx, y: round4(neckBaseY) },
    leftShoulder,
    rightShoulder,
    chestCenter: { x: cx, y: round4(chestCenterY) },
    leftWaist: { x: round4(cx - waistHalfX), y: round4(waistY) },
    rightWaist: { x: round4(cx + waistHalfX), y: round4(waistY) },
    leftHip: { x: round4(cx - hipHalfX), y: round4(hipY) },
    rightHip: { x: round4(cx + hipHalfX), y: round4(hipY) },
    pelvisCenter: { x: cx, y: round4(pelvisY) },
    leftElbow: { x: round4(cx - armSpanX), y: round4(elbowY) },
    rightElbow: { x: round4(cx + armSpanX), y: round4(elbowY) },
    leftWrist: { x: round4(cx - armSpanX - 0.012), y: round4(wristY) },
    rightWrist: { x: round4(cx + armSpanX + 0.012), y: round4(wristY) },
    leftKnee: { x: round4(cx - hipLegX), y: round4(kneeY) },
    rightKnee: { x: round4(cx + hipLegX), y: round4(kneeY) },
    leftAnkle: { x: round4(cx - hipLegX * 0.94), y: round4(ankleY) },
    rightAnkle: { x: round4(cx + hipLegX * 0.94), y: round4(ankleY) },
    leftFoot: { x: round4(cx - hipLegX * 1.05), y: round4(footY) },
    rightFoot: { x: round4(cx + hipLegX * 1.05), y: round4(footY) },
  };
}

function estimateMeasurementsCm(proportions, heightCm, genderPresentation) {
  const h = clamp(Number(heightCm) || (genderPresentation === 'male' ? 175 : genderPresentation === 'female' ? 165 : 170), 80, 250);

  // Ellipse circumference approximation calibrated to human anthropometric width-to-girth ratios
  const ellipseGirth = (widthCm, depthRatio) => {
    const a = widthCm / 2;
    const b = (widthCm * depthRatio) / 2;
    return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b)));
  };

  const shoulderWidthCm = round1(h * proportions.shoulderWidthRatio);
  const chestWidthCm = h * proportions.chestWidthRatio * 0.88;
  const waistWidthCm = h * proportions.waistWidthRatio * 0.90;
  const hipWidthCm = h * proportions.hipWidthRatio * 0.92;
  const thighWidthCm = h * proportions.thighWidthRatio * 1.0;

  return {
    heightCm: round1(h),
    shoulderWidthCm,
    chestCm: round1(clamp(ellipseGirth(chestWidthCm, 0.72), 68, 150)),
    waistCm: round1(clamp(ellipseGirth(waistWidthCm, 0.73), 50, 145)),
    hipsCm: round1(clamp(ellipseGirth(hipWidthCm, 0.76), 72, 155)),
    torsoLengthCm: round1(h * proportions.torsoLengthRatio),
    armLengthCm: round1(h * proportions.armLengthRatio),
    inseamCm: round1(h * proportions.legLengthRatio * 0.93),
    thighCm: round1(clamp(ellipseGirth(thighWidthCm, 0.95), 38, 88)),
  };
}

// ─── Optional VLM Semantic Fusion ────────────────────────────────────────────

async function tryVlmRefinement(resizedJpegBuf, cvAnalysis, options = {}) {
  const aiRouter = options.aiRouter;
  if (!aiRouter || typeof aiRouter.analyzeImage !== 'function') return null;

  const prompt = `Analyze the person in this image for fashion mannequin sizing. Return ONLY valid JSON:
{
  "genderPresentation": "male" | "female" | "neutral",
  "bodyType": "ectomorph" | "average" | "mesomorph" | "endomorph" | "hourglass" | "pear",
  "poseType": "front_standing" | "three_quarter" | "relaxed_asymmetric" | "upper_body_only",
  "framing": "full_body" | "three_quarter_body" | "upper_body",
  "occlusionNotes": ["optional short snake_case strings"],
  "estimatedRatios": {
    "shoulderWidthRatio": 0.19..0.34,
    "chestWidthRatio": 0.16..0.32,
    "waistWidthRatio": 0.12..0.30,
    "hipWidthRatio": 0.16..0.34,
    "torsoLengthRatio": 0.24..0.38,
    "legLengthRatio": 0.38..0.54
  }
}`;

  const base64 = resizedJpegBuf.toString('base64');
  let timer;
  try {
    const res = await Promise.race([
      aiRouter.analyzeImage(base64, prompt, { maxTokens: 500 }),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('vlm_timeout')), VLM_TIMEOUT_MS);
      }),
    ]);
    clearTimeout(timer);
    if (!res?.text) return null;
    const match = /\{[\s\S]*\}/.exec(res.text);
    if (!match) return null;
    return JSON.parse(match[0]);
  } catch {
    clearTimeout(timer);
    return null;
  }
}

// ─── Main Derivation Entry Point ─────────────────────────────────────────────

export async function deriveMannequinFromPhoto(input, options = {}) {
  const t0 = Date.now();
  const photoInput = input?.photoBuffer || input?.photoBase64 || input?.photoUrl || input;
  const buf = await loadSafeImageBuffer(photoInput, {
    allowLocalFiles: Boolean(options.allowLocalFiles),
    allowRawBase64: true,
    fetchImpl: options.fetchImpl,
    dnsLookup: options.dnsLookup,
  });

  const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
  const heightHint = input?.heightCm ?? options.heightCm ?? '';
  const genderHint = input?.gender ?? options.gender ?? '';
  const useVlm = (input?.useVlmRefinement ?? options.useVlmRefinement) !== false && Boolean(options.aiRouter);
  const cacheKey = `${sha256}:${heightHint}:${genderHint}:${useVlm}`;

  if (!options.bypassCache && derivationCache.has(cacheKey)) {
    const cachedSpec = derivationCache.get(cacheKey);
    derivationCache.delete(cacheKey);
    derivationCache.set(cacheKey, cachedSpec);
    return {
      success: true,
      mannequinSpec: cachedSpec,
      cached: true,
      elapsedMs: Date.now() - t0,
    };
  }

  let metadata;
  try {
    metadata = await sharp(buf, { limitInputPixels: MAX_INPUT_PIXELS }).rotate().metadata();
  } catch {
    throw createCodedError('Photo is corrupt or unsupported image format', 422, 'invalid_photo');
  }

  if (!metadata?.width || !metadata?.height || metadata.width < 48 || metadata.height < 48) {
    throw createCodedError('Photo resolution is too small (minimum 48x48)', 422, 'invalid_photo');
  }

  // Normalize to bounded analysis grid (max 192x256 for fast CV segmentation & <120ms cold p95)
  const targetMaxW = 192;
  const targetMaxH = 256;
  const pipeline = sharp(buf, { limitInputPixels: MAX_INPUT_PIXELS })
    .rotate()
    .resize(targetMaxW, targetMaxH, {
      fit: metadata.width < 120 && metadata.height < 160 ? 'inside' : 'inside',
      withoutEnlargement: metadata.width >= 120 || metadata.height >= 160,
    })
    .ensureAlpha();

  let rgba;
  let info;
  try {
    ({ data: rgba, info } = await pipeline.raw().toBuffer({ resolveWithObject: true }));
  } catch {
    throw createCodedError('Photo is truncated or corrupt image stream', 422, 'invalid_photo');
  }
  const W = info.width;
  const H = info.height;

  const segResult = segmentPersonMask(rgba, W, H);
  const { mask, luma, labData, faceAnchor, isGrayscale, borderClusters } = segResult;
  const geo = analyzeSilhouetteGeometry(mask, rgba, labData, luma, W, H, { faceAnchor, isGrayscale });

  if (!geo.valid) {
    throw createCodedError(
      'Could not isolate a human figure from the uploaded photo',
      422,
      'invalid_photo'
    );
  }

  const { appearance, skinConfidence } = extractSkinAppearance(
    mask,
    rgba,
    labData,
    W,
    H,
    geo.headBounds,
    geo.lightingLuma,
    isGrayscale,
    borderClusters
  );

  // Map gender presentation (never flip to female solely from noisy silhouette when caller didn't specify)
  let genderPresentation = 'neutral';
  if (genderHint === 'male') genderPresentation = 'male';
  else if (genderHint === 'female') genderPresentation = 'female';

  let proportions = { ...geo.proportions };
  let bodyType = geo.bodyType;
  let poseType = geo.poseType;
  let framing = geo.framing;
  let derivationMethod = 'cv_silhouette_v1';
  const unknowns = [...geo.unknowns];
  if (skinConfidence === 'low') unknowns.push('skin_tone_occluded_or_uncertain');

  // Optional VLM fusion
  if (useVlm) {
    const jpegForVlm = await sharp(rgba, { raw: { width: W, height: H, channels: 4 } })
      .jpeg({ quality: 80 })
      .toBuffer();
    const vlm = await tryVlmRefinement(jpegForVlm, geo, options);
    if (vlm && typeof vlm === 'object') {
      derivationMethod = 'cv_plus_vlm_v1';
      if (['male', 'female', 'neutral'].includes(vlm.genderPresentation) && !genderHint) {
        genderPresentation = vlm.genderPresentation;
      }
      if (['ectomorph', 'average', 'mesomorph', 'endomorph', 'hourglass', 'pear'].includes(vlm.bodyType)) {
        bodyType = vlm.bodyType;
      }
      if (['front_standing', 'three_quarter', 'relaxed_asymmetric', 'upper_body_only'].includes(vlm.poseType)) {
        poseType = vlm.poseType;
      }
      if (['full_body', 'three_quarter_body', 'upper_body'].includes(vlm.framing)) {
        framing = vlm.framing;
      }
      if (Array.isArray(vlm.occlusionNotes)) {
        for (const note of vlm.occlusionNotes) {
          if (typeof note === 'string' && note.trim() && !unknowns.includes(note.trim())) {
            unknowns.push(note.trim());
          }
        }
      }
      if (vlm.estimatedRatios && typeof vlm.estimatedRatios === 'object') {
        const cvHasOcclusion = geo.confidence.waistHips === 'low' || unknowns.some((u) => u.includes('occlud'));
        const wCv = cvHasOcclusion ? 0.35 : 0.65;
        const wVlm = 1 - wCv;
        const blendBounds = {
          shoulderWidthRatio: [0.19, 0.34],
          chestWidthRatio: [0.16, 0.32],
          waistWidthRatio: [0.12, 0.30],
          hipWidthRatio: [0.16, 0.34],
          torsoLengthRatio: [0.24, 0.38],
          legLengthRatio: [0.38, 0.54],
        };
        for (const [k, [lo, hi]] of Object.entries(blendBounds)) {
          const v = Number(vlm.estimatedRatios[k]);
          if (Number.isFinite(v) && v >= lo && v <= hi) {
            // Clamp within +/- 25% of geometric CV envelope
            const envLo = Math.max(lo, proportions[k] * 0.75);
            const envHi = Math.min(hi, proportions[k] * 1.25);
            proportions[k] = round4(clamp(proportions[k] * wCv + v * wVlm, envLo, envHi));
          }
        }
        proportions.shoulderToHipRatio = round4(proportions.shoulderWidthRatio / Math.max(0.01, proportions.hipWidthRatio));
        proportions.waistToHipRatio = round4(proportions.waistWidthRatio / Math.max(0.01, proportions.hipWidthRatio));
      }
    }
  }

  const landmarks = buildLandmarksFromProportions(proportions, CANVAS_WIDTH, CANVAS_HEIGHT);
  const estimatedMeasurementsCm = estimateMeasurementsCm(proportions, heightHint, genderPresentation);

  const perZone = {
    shoulders: geo.confidence.shoulders,
    torso: geo.confidence.torso,
    waistHips: geo.confidence.waistHips,
    legs: geo.confidence.legs,
    skinTone: skinConfidence,
  };
  const levelToScore = { high: 0.9, medium: 0.65, low: 0.35 };
  const rawScore =
    (levelToScore[perZone.shoulders] * 0.25 +
      levelToScore[perZone.torso] * 0.25 +
      levelToScore[perZone.waistHips] * 0.25 +
      levelToScore[perZone.legs] * 0.15 +
      levelToScore[perZone.skinTone] * 0.1) -
    (unknowns.includes('subject_area_small_low_contrast') ? 0.18 : 0);
  const score = round4(clamp(rawScore, 0.2, 0.95));
  const overall = score >= 0.75 ? 'high' : score >= 0.5 ? 'medium' : 'low';

  const mannequinSpec = {
    schemaVersion: 'mannequin-spec/v1',
    id: `mq_${sha256.slice(0, 16)}`,
    sourcePhotoSha256: sha256,
    derivationMethod,
    canvasWidth: CANVAS_WIDTH,
    canvasHeight: CANVAS_HEIGHT,
    genderPresentation,
    bodyType,
    pose: {
      type: poseType,
      framing,
      facingAngleDeg: geo.facingAngleDeg,
    },
    proportions,
    landmarks,
    appearance,
    estimatedMeasurementsCm,
    confidence: {
      overall,
      score,
      perZone,
    },
    unknowns,
    derivedAt: new Date().toISOString(),
  };

  if (derivationCache.size >= DERIVATION_CACHE_MAX) {
    const oldestKey = derivationCache.keys().next().value;
    derivationCache.delete(oldestKey);
  }
  derivationCache.set(cacheKey, mannequinSpec);

  return {
    success: true,
    mannequinSpec,
    cached: false,
    elapsedMs: Date.now() - t0,
  };
}

export function clearDerivationCache() {
  derivationCache.clear();
}

export function getDerivationCacheStats() {
  return { size: derivationCache.size, maxSize: DERIVATION_CACHE_MAX };
}
