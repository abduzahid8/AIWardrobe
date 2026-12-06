import 'dotenv/config';
import crypto from 'node:crypto';
import dns from 'node:dns';
import sharp from 'sharp';

try {
  dns.setDefaultResultOrder('ipv4first');
} catch {
  // Ignore on runtimes without setDefaultResultOrder
}

/**
 * Zero-dependency AWS SigV4 S3 client for Cloudflare R2 (`aiwardrobe-catalog`).
 * Uses native `node:crypto` + `fetch` + `sharp` (already in package.json).
 */

function sha256Hex(data) {
  return crypto.createHash('sha256').update(data).digest('hex');
}

function hmacSha256(key, data) {
  return crypto.createHmac('sha256', key).update(data).digest();
}

function encodeS3Key(key) {
  return String(key || '')
    .replace(/^\/+/, '')
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/');
}

export function getR2ConfigFromEnv(env = process.env) {
  const endpoint = String(env.R2_ENDPOINT || '').trim().replace(/\/+$/, '');
  const bucket = String(env.R2_BUCKET || '').trim();
  const accessKeyId = String(env.R2_ACCESS_KEY_ID || '').trim();
  const secretAccessKey = String(env.R2_SECRET_ACCESS_KEY || '').trim();
  const publicUrl = String(env.R2_PUBLIC_URL || '').trim().replace(/\/+$/, '');
  return {
    configured: Boolean(endpoint && bucket && accessKeyId && secretAccessKey),
    endpoint,
    bucket,
    accessKeyId,
    secretAccessKey,
    publicUrl,
  };
}

export function signR2Request({
  method,
  endpoint,
  bucket,
  key,
  accessKeyId,
  secretAccessKey,
  body = Buffer.alloc(0),
  contentType = '',
  region = 'auto',
  now = new Date(),
}) {
  const cleanKey = encodeS3Key(key);
  const url = new URL(`${endpoint.replace(/\/+$/, '')}/${encodeURIComponent(bucket)}/${cleanKey}`);
  const amzDate = now.toISOString().replace(/[:-]|\.\d{3}/g, '');
  const dateStamp = amzDate.slice(0, 8);
  const payloadHash = sha256Hex(body);

  const headers = {
    host: url.host,
    'x-amz-content-sha256': payloadHash,
    'x-amz-date': amzDate,
  };
  if (contentType) headers['content-type'] = contentType;

  const sortedHeaderKeys = Object.keys(headers).sort();
  const canonicalHeaders = sortedHeaderKeys.map((k) => `${k}:${headers[k]}\n`).join('');
  const signedHeaders = sortedHeaderKeys.join(';');

  const canonicalRequest = [
    method.toUpperCase(),
    url.pathname,
    '',
    canonicalHeaders,
    signedHeaders,
    payloadHash,
  ].join('\n');

  const credentialScope = `${dateStamp}/${region}/s3/aws4_request`;
  const stringToSign = [
    'AWS4-HMAC-SHA256',
    amzDate,
    credentialScope,
    sha256Hex(canonicalRequest),
  ].join('\n');

  const kDate = hmacSha256(`AWS4${secretAccessKey}`, dateStamp);
  const kRegion = hmacSha256(kDate, region);
  const kService = hmacSha256(kRegion, 's3');
  const kSigning = hmacSha256(kService, 'aws4_request');
  const signature = crypto.createHmac('sha256', kSigning).update(stringToSign).digest('hex');

  headers.authorization =
    `AWS4-HMAC-SHA256 Credential=${accessKeyId}/${credentialScope}, SignedHeaders=${signedHeaders}, Signature=${signature}`;

  return { url: url.toString(), headers };
}

export async function optimizeCatalogImageJpeg(rawBuffer, { maxDimension = 800, quality = 78 } = {}) {
  const jpeg = await sharp(rawBuffer, { limitInputPixels: 50_000_000 })
    .rotate()
    .resize(maxDimension, maxDimension, { fit: 'inside', withoutEnlargement: true })
    .jpeg({ quality, mozjpeg: true })
    .toBuffer();
  return {
    buffer: jpeg,
    sha256: sha256Hex(jpeg),
    bytes: jpeg.length,
    contentType: 'image/jpeg',
  };
}

export async function r2PutObject(key, body, { contentType = 'image/jpeg', config = getR2ConfigFromEnv(), fetchImpl = fetch } = {}) {
  if (!config.configured) throw new Error('R2 credentials are not configured in environment.');
  const payload = Buffer.isBuffer(body) ? body : Buffer.from(body);
  const signed = signR2Request({
    method: 'PUT',
    endpoint: config.endpoint,
    bucket: config.bucket,
    key,
    accessKeyId: config.accessKeyId,
    secretAccessKey: config.secretAccessKey,
    body: payload,
    contentType,
  });
  const res = await fetchImpl(signed.url, {
    method: 'PUT',
    headers: { ...signed.headers, 'cache-control': 'public, max-age=2592000, immutable' },
    body: payload,
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`R2 PUT ${key} failed (${res.status}): ${errText.slice(0, 200)}`);
  }
  const cleanKey = encodeS3Key(key);
  return {
    ok: true,
    key,
    sha256: sha256Hex(payload),
    bytes: payload.length,
    publicUrl: config.publicUrl ? `${config.publicUrl}/${cleanKey}` : null,
  };
}

export async function r2HeadObject(key, { config = getR2ConfigFromEnv(), fetchImpl = fetch } = {}) {
  if (!config.configured) throw new Error('R2 credentials are not configured in environment.');
  const signed = signR2Request({
    method: 'HEAD',
    endpoint: config.endpoint,
    bucket: config.bucket,
    key,
    accessKeyId: config.accessKeyId,
    secretAccessKey: config.secretAccessKey,
  });
  const res = await fetchImpl(signed.url, {
    method: 'HEAD',
    headers: signed.headers,
    signal: AbortSignal.timeout(15000),
  });
  const cleanKey = encodeS3Key(key);
  const publicUrl = config.publicUrl ? `${config.publicUrl}/${cleanKey}` : null;
  if (res.status === 404) {
    return { exists: false, etag: null, contentLength: null, key, publicUrl };
  }
  if (!res.ok) {
    throw new Error(`R2 HEAD ${key} failed (${res.status})`);
  }
  const rawLen = res.headers?.get?.('content-length');
  const parsedLen = rawLen !== null && rawLen !== undefined ? Number.parseInt(String(rawLen), 10) : null;
  return {
    exists: true,
    etag: res.headers?.get?.('etag') || null,
    contentLength: Number.isFinite(parsedLen) ? parsedLen : null,
    key,
    publicUrl,
  };
}

export async function r2DeleteObject(key, { config = getR2ConfigFromEnv(), fetchImpl = fetch } = {}) {
  if (!config.configured) throw new Error('R2 credentials are not configured in environment.');
  const signed = signR2Request({
    method: 'DELETE',
    endpoint: config.endpoint,
    bucket: config.bucket,
    key,
    accessKeyId: config.accessKeyId,
    secretAccessKey: config.secretAccessKey,
  });
  const res = await fetchImpl(signed.url, {
    method: 'DELETE',
    headers: signed.headers,
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok && res.status !== 404) {
    const errText = await res.text().catch(() => '');
    throw new Error(`R2 DELETE ${key} failed (${res.status}): ${errText.slice(0, 200)}`);
  }
  return { ok: true, key };
}
