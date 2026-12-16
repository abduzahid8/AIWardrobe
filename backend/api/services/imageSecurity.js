import dns from 'node:dns/promises';
import fs from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const FETCH_TIMEOUT_MS = 8000;
const MAX_REDIRECTS = 2;

function codedError(message, statusCode = 422, code = 'unsafe_image_uri') {
  const error = new Error(message);
  error.statusCode = statusCode;
  error.code = code;
  return error;
}

function ipv4ToInt(ip) {
  const parts = ip.split('.').map(Number);
  if (parts.length !== 4 || parts.some((value) => !Number.isInteger(value) || value < 0 || value > 255)) return null;
  return (((parts[0] << 24) >>> 0) + (parts[1] << 16) + (parts[2] << 8) + parts[3]) >>> 0;
}

function isBlockedIpv4Int(value) {
  if (value === null) return true;
  const a = (value >>> 24) & 0xff;
  const b = (value >>> 16) & 0xff;
  const c = (value >>> 8) & 0xff;
  if (
    a === 0 || a === 10 || (a === 100 && b >= 64 && b <= 127) || a === 127 ||
    (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && (b === 0 && (c === 0 || c === 2))) || (a === 192 && b === 168) ||
    (a === 198 && (b === 18 || b === 19)) || (a === 198 && b === 51 && c === 100) ||
    (a === 203 && b === 0 && c === 113) || a >= 224
  ) return true;
  return false;
}

function expandIpv6(ip) {
  let clean = ip;
  const lastColon = clean.lastIndexOf(':');
  let ipv4Words = null;
  if (lastColon !== -1 && clean.slice(lastColon + 1).includes('.')) {
    const value = ipv4ToInt(clean.slice(lastColon + 1));
    if (value === null) return null;
    ipv4Words = [(value >>> 16) & 0xffff, value & 0xffff];
    clean = clean.slice(0, lastColon);
    if (!clean.includes(':')) clean += ':';
  }
  const targetLength = ipv4Words ? 6 : 8;
  const halves = clean.split('::');
  if (halves.length > 2) return null;
  const parse = (part) => {
    if (!part) return [];
    const groups = part.split(':');
    if (groups.some((group) => !/^[0-9a-f]{1,4}$/i.test(group))) return null;
    return groups.map((group) => parseInt(group, 16));
  };
  let words;
  if (halves.length === 1) {
    words = parse(halves[0]);
    if (!words || words.length !== targetLength) return null;
  } else {
    const left = parse(halves[0]);
    const right = parse(halves[1]);
    if (!left || !right) return null;
    const missing = targetLength - left.length - right.length;
    if (missing < 1) return null;
    words = [...left, ...Array(missing).fill(0), ...right];
  }
  return ipv4Words ? [...words, ...ipv4Words] : words;
}

export function isPrivateOrReservedIp(rawIp) {
  if (typeof rawIp !== 'string' || !rawIp.trim()) return true;
  let ip = rawIp.trim().toLowerCase();
  if (ip.startsWith('[') && ip.endsWith(']')) ip = ip.slice(1, -1);
  const zone = ip.indexOf('%');
  if (zone !== -1) ip = ip.slice(0, zone);
  const family = net.isIP(ip);
  if (family === 4) return isBlockedIpv4Int(ipv4ToInt(ip));
  if (family !== 6) return true;

  const words = expandIpv6(ip);
  if (!words) return true;
  if (words.every((word) => word === 0)) return true;
  if (words.slice(0, 7).every((word) => word === 0) && words[7] === 1) return true;
  if (words.slice(0, 5).every((word) => word === 0) && words[5] === 0xffff) {
    return isBlockedIpv4Int(((words[6] << 16) | words[7]) >>> 0);
  }
  if (words.slice(0, 4).every((word) => word === 0) && words[4] === 0xffff && words[5] === 0) {
    return isBlockedIpv4Int(((words[6] << 16) | words[7]) >>> 0);
  }
  if (words.slice(0, 6).every((word) => word === 0)) {
    return isBlockedIpv4Int(((words[6] << 16) | words[7]) >>> 0);
  }
  if (words[0] === 0x0064 && words[1] === 0xff9b && words.slice(2, 6).every((word) => word === 0)) {
    return isBlockedIpv4Int(((words[6] << 16) | words[7]) >>> 0);
  }
  if (words[0] === 0x0064 && words[1] === 0xff9b && words[2] === 1) return true;
  if (words[0] === 0x2002) return isBlockedIpv4Int(((words[1] << 16) | words[2]) >>> 0);
  if ((words[0] & 0xfe00) === 0xfc00 || (words[0] & 0xffc0) === 0xfe80 || (words[0] & 0xff00) === 0xff00) return true;
  if (words[0] === 0x0100 && words[1] === 0 && words[2] === 0 && words[3] === 0) return true;
  return false;
}

export async function validateRemoteImageUrl(rawUrl, { dnsLookup = (hostname) => dns.lookup(hostname, { all: true }) } = {}) {
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw codedError('Invalid image URL');
  }
  if (parsed.protocol !== 'https:' || parsed.username || parsed.password) {
    throw codedError('Only credential-free https:// image URLs are allowed');
  }
  const host = parsed.hostname.toLowerCase().replace(/\.+$/, '');
  if (!host || host === 'localhost' || /\.(?:localhost|local|internal|arpa)$/.test(host)) {
    throw codedError('Blocked internal hostname', 422, 'ssrf_blocked');
  }
  const normalizedHost = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  if (net.isIP(normalizedHost)) {
    if (isPrivateOrReservedIp(normalizedHost)) throw codedError('Blocked private or reserved IP address', 422, 'ssrf_blocked');
    return parsed;
  }
  let records;
  try {
    records = await dnsLookup(normalizedHost);
  } catch {
    throw codedError('Unable to resolve image host', 502, 'remote_fetch_failed');
  }
  if (!Array.isArray(records) || records.length === 0) throw codedError('No DNS records for image host', 502, 'remote_fetch_failed');
  for (const record of records) {
    const address = typeof record === 'string' ? record : record?.address;
    if (isPrivateOrReservedIp(address)) throw codedError('Resolved IP is private or reserved', 422, 'ssrf_blocked');
  }
  return parsed;
}

async function readLimited(body, maxBytes) {
  if (!body) throw codedError('Empty image response body', 502, 'remote_fetch_failed');
  const reader = body.getReader?.();
  if (!reader) {
    const bytes = Buffer.from(await body.arrayBuffer());
    if (bytes.length > maxBytes) throw codedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
    return bytes;
  }
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value?.byteLength || 0;
    if (total > maxBytes) {
      await reader.cancel().catch(() => {});
      throw codedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
    }
    if (value) chunks.push(Buffer.from(value));
  }
  return Buffer.concat(chunks, total);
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
    if (!input.length) throw codedError('Image buffer is empty', 422, 'invalid_photo');
    if (input.length > maxBytes) throw codedError('Image exceeds 10MB limit', 422, 'image_too_large');
    return input;
  }
  if (typeof input !== 'string' || !input.trim()) throw codedError('Image input must be a non-empty string or Buffer', 400, 'invalid_input');
  const trimmed = input.trim();
  if (trimmed.startsWith('data:')) {
    const match = /^data:(image\/(?:png|jpeg|jpg|webp|gif|heic|heif));base64,([A-Za-z0-9+/=\s]+)$/i.exec(trimmed);
    if (!match) throw codedError('Unsupported or malformed image data URI');
    const bytes = Buffer.from(match[2].replace(/\s+/g, ''), 'base64');
    if (!bytes.length) throw codedError('Empty base64 image', 422, 'invalid_photo');
    if (bytes.length > maxBytes) throw codedError('Image exceeds 10MB limit', 422, 'image_too_large');
    return bytes;
  }
  if (/^https?:\/\//i.test(trimmed)) {
    let url = trimmed;
    for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
      await validateRemoteImageUrl(url, { dnsLookup });
      if (typeof fetchImpl !== 'function') throw codedError('Fetch implementation unavailable', 502, 'remote_fetch_failed');
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), timeoutMs);
      let response;
      try {
        response = await fetchImpl(url, {
          method: 'GET', redirect: 'manual', signal: controller.signal,
          headers: { Accept: 'image/png,image/jpeg,image/webp,image/*;q=0.8' },
        });
      } catch (error) {
        if (error?.name === 'AbortError') throw codedError('Remote image fetch timed out', 502, 'remote_fetch_timeout');
        throw codedError(`Remote image fetch failed: ${error?.message || 'network error'}`, 502, 'remote_fetch_failed');
      } finally {
        clearTimeout(timeout);
      }
      if (response.status >= 300 && response.status < 400) {
        const location = response.headers?.get?.('location');
        if (!location || hop === MAX_REDIRECTS) throw codedError('Too many or invalid redirects on image fetch', 502, 'remote_fetch_failed');
        url = new URL(location, url).toString();
        continue;
      }
      if (!response.ok) throw codedError(`Remote image returned HTTP ${response.status}`, 502, 'remote_fetch_failed');
      const contentLength = Number(response.headers?.get?.('content-length'));
      if (Number.isFinite(contentLength) && contentLength > maxBytes) throw codedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
      const bytes = response.body ? await readLimited(response.body, maxBytes) : Buffer.from(await response.arrayBuffer());
      if (!bytes.length) throw codedError('Empty remote image', 422, 'invalid_photo');
      if (bytes.length > maxBytes) throw codedError('Remote image exceeds 10MB limit', 422, 'image_too_large');
      return bytes;
    }
  }
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) throw codedError('Unsupported URI scheme for image');
  if (allowLocalFiles) {
    const looksLikePath = trimmed.startsWith('/') || trimmed.startsWith('./') || trimmed.startsWith('../') || /\.(png|jpe?g|webp|gif|heic)$/i.test(trimmed);
    if (looksLikePath) {
      const resolved = path.resolve(trimmed);
      const stat = await fs.stat(resolved).catch(() => null);
      if (!stat?.isFile()) throw codedError(`Local image file not found: ${trimmed}`, 422, 'invalid_photo');
      if (stat.size > maxBytes) throw codedError('Local image exceeds 10MB limit', 422, 'image_too_large');
      return fs.readFile(resolved);
    }
  }
  if (allowRawBase64 && /^[A-Za-z0-9+/=\s]{16,}$/.test(trimmed)) {
    const bytes = Buffer.from(trimmed.replace(/\s+/g, ''), 'base64');
    if (bytes.length > 0 && bytes.length <= maxBytes) return bytes;
  }
  throw codedError('Unsafe or unsupported image URI');
}
