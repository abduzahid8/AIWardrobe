export const ENHANCE_MAX_BODY_BYTES = 4_300_000;
export const ENHANCE_MAX_SKEW_MS = 45_000;

const encoder = new TextEncoder();

function toHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

function fromHex(hex) {
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return bytes;
}

async function sha256Hex(bodyBytes) {
  const digest = await crypto.subtle.digest('SHA-256', bodyBytes);
  return toHex(new Uint8Array(digest));
}

async function importHmacKey(secret, usage) {
  return crypto.subtle.importKey(
    'raw',
    encoder.encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    [usage],
  );
}

/**
 * Signs raw binary image bytes for transport from Supabase Edge to Vercel enhance-node.
 */
export async function signEnhanceTransport({
  secret,
  bodyBytes,
  timestamp = String(Date.now()),
  nonce = crypto.randomUUID(),
}) {
  if (typeof secret !== 'string' || secret.length < 32) {
    throw new Error('ENHANCE_COMPUTE_SECRET must be at least 32 characters');
  }
  if (!(bodyBytes instanceof Uint8Array) || bodyBytes.byteLength === 0 || bodyBytes.byteLength > ENHANCE_MAX_BODY_BYTES) {
    throw new Error('Invalid enhance payload size');
  }
  if (!/^\d{13}$/.test(timestamp) || !/^[A-Za-z0-9_-]{8,128}$/.test(nonce)) {
    throw new Error('Invalid transport timestamp or nonce');
  }

  const bodyHash = await sha256Hex(bodyBytes);
  const key = await importHmacKey(secret, 'sign');
  const sig = await crypto.subtle.sign(
    'HMAC',
    key,
    encoder.encode(`${timestamp}\n${nonce}\n${bodyHash}`),
  );

  return {
    'x-enhance-timestamp': timestamp,
    'x-enhance-nonce': nonce,
    'x-enhance-signature': toHex(new Uint8Array(sig)),
  };
}

/**
 * Constant-time Web Crypto HMAC-SHA256 verification of raw binary image transport.
 */
export async function verifyEnhanceTransport({
  secret,
  bodyBytes,
  timestamp,
  nonce,
  signature,
  nowMs = Date.now(),
}) {
  if (typeof secret !== 'string' || secret.length < 32) {
    return false;
  }
  if (
    !(bodyBytes instanceof Uint8Array) ||
    bodyBytes.byteLength === 0 ||
    bodyBytes.byteLength > ENHANCE_MAX_BODY_BYTES
  ) {
    return false;
  }
  if (typeof timestamp !== 'string' || !/^\d{13}$/.test(timestamp)) {
    return false;
  }
  const tsMs = Number(timestamp);
  if (!Number.isFinite(tsMs) || Math.abs(nowMs - tsMs) > ENHANCE_MAX_SKEW_MS) {
    return false;
  }
  if (typeof nonce !== 'string' || !/^[A-Za-z0-9_-]{8,128}$/.test(nonce)) {
    return false;
  }
  if (typeof signature !== 'string' || !/^[0-9a-f]{64}$/i.test(signature)) {
    return false;
  }

  const bodyHash = await sha256Hex(bodyBytes);
  const key = await importHmacKey(secret, 'verify');
  return crypto.subtle.verify(
    'HMAC',
    key,
    fromHex(signature),
    encoder.encode(`${timestamp}\n${nonce}\n${bodyHash}`),
  );
}
