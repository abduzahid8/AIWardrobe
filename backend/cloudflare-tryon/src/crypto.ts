// The pinned TypeScript predates workerd's native base64 methods.
declare global {
  interface Uint8Array {
    toBase64(): string;
  }
  interface Uint8ArrayConstructor {
    fromBase64(input: string): Uint8Array<ArrayBuffer>;
  }
}

const encoder = new TextEncoder();

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const buffer = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(buffer).set(bytes);
  return buffer;
}

function toHex(bytes: Uint8Array): string {
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

function fromHex(value: string): Uint8Array {
  if (!/^[0-9a-f]{64}$/i.test(value)) return new Uint8Array();
  const bytes = new Uint8Array(value.length / 2);
  for (let index = 0; index < bytes.length; index += 1) {
    bytes[index] = Number.parseInt(value.slice(index * 2, index * 2 + 2), 16);
  }
  return bytes;
}

async function hmacKey(secret: string): Promise<CryptoKey> {
  return crypto.subtle.importKey('raw', encoder.encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, [
    'sign',
    'verify',
  ]);
}

export async function signHmac(secret: string, message: Uint8Array): Promise<string> {
  const signature = await crypto.subtle.sign('HMAC', await hmacKey(secret), toArrayBuffer(message));
  return toHex(new Uint8Array(signature));
}

export async function verifyHmac(secret: string, message: Uint8Array, signature: string): Promise<boolean> {
  const parsed = fromHex(signature);
  if (!secret || parsed.length !== 32) return false;
  return crypto.subtle.verify('HMAC', await hmacKey(secret), toArrayBuffer(parsed), toArrayBuffer(message));
}

export async function sha256Hex(value: ArrayBuffer | Uint8Array | string): Promise<string> {
  const data =
    typeof value === 'string'
      ? encoder.encode(value)
      : value instanceof ArrayBuffer
        ? value
        : toArrayBuffer(value);
  const digest = await crypto.subtle.digest('SHA-256', data);
  return toHex(new Uint8Array(digest));
}

export function hmacMessage(timestamp: string, nonce: string, body: Uint8Array): Uint8Array {
  const prefix = encoder.encode(`${timestamp}.${nonce}.`);
  const message = new Uint8Array(prefix.length + body.length);
  message.set(prefix, 0);
  message.set(body, prefix.length);
  return message;
}

export function bytesToBase64(bytes: Uint8Array): string {
  return bytes.toBase64();
}
