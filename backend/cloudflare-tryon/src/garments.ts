import basics from './basics.json';
import { sha256Hex } from './crypto';
import { InputError, validateGarmentUrl, allowedGarmentHosts } from './ssrf';

const MAX_GARMENT_BYTES = 8 * 1024 * 1024;
const APPROVED_CATALOG_PREFIX = 'catalog-tryon/approved/v1/';

export type GarmentCategory = 'bottoms' | 'tops' | 'layer' | 'shoes' | 'one-pieces';
export type GarmentPhotoType = 'flat-lay' | 'model' | 'auto';

export interface RequestedGarment {
  id: string;
  name?: string;
  category: GarmentCategory;
  source: 'catalog' | 'user';
  imageUrl: string;
  garmentPhotoType?: GarmentPhotoType;
}

export interface ResolvedGarment extends RequestedGarment {
  loadBytes: () => Promise<Uint8Array>;
  sha256: string;
}

interface CatalogApproval {
  skuId?: unknown;
  category?: unknown;
  publicInferenceAllowed?: unknown;
  rightsBasis?: unknown;
  imageUrl?: unknown;
  sourceImageSha256?: unknown;
}

export async function readBounded(response: Request | Response, maxBytes: number): Promise<Uint8Array> {
  const declared = Number(response.headers.get('content-length'));
  if (Number.isFinite(declared) && declared > maxBytes) {
    throw new InputError('Image or request exceeds the size limit', 413, 'GARMENT_TOO_LARGE');
  }
  if (!response.body) throw new InputError('Empty body');
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      throw new InputError('Image or request exceeds the size limit', 413, 'GARMENT_TOO_LARGE');
    }
    chunks.push(value);
  }
  if (!total) throw new InputError('Empty body');
  const output = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    output.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return output;
}

function isSupportedImage(bytes: Uint8Array): boolean {
  const startsWith = (...values: number[]) => values.every((value, index) => bytes[index] === value);
  const isPng = startsWith(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a);
  const isJpeg = startsWith(0xff, 0xd8, 0xff);
  const isWebp =
    bytes.length >= 12 &&
    String.fromCharCode(...bytes.subarray(0, 4)) === 'RIFF' &&
    String.fromCharCode(...bytes.subarray(8, 12)) === 'WEBP';
  return isPng || isJpeg || isWebp;
}

async function validateCatalogApproval(env: Env, garment: RequestedGarment, imageUrl: URL): Promise<string> {
  const key = `${APPROVED_CATALOG_PREFIX}${encodeURIComponent(garment.id)}.json`;
  const object = await env.MANNEQUIN_BANK.get(key);
  if (!object || object.size > 64 * 1024) {
    throw new InputError(
      'Catalog item does not have a verified inference-rights record',
      403,
      'CATALOG_RIGHTS_UNVERIFIED'
    );
  }
  let approval: CatalogApproval;
  try {
    approval = JSON.parse(await object.text()) as CatalogApproval;
  } catch {
    throw new InputError('Catalog inference-rights record is invalid', 403, 'CATALOG_RIGHTS_UNVERIFIED');
  }
  let approvedUrl: URL;
  try {
    approvedUrl = new URL(String(approval.imageUrl || ''));
  } catch {
    throw new InputError('Catalog inference-rights record is invalid', 403, 'CATALOG_RIGHTS_UNVERIFIED');
  }
  if (
    approval.skuId !== garment.id ||
    approval.category !== garment.category ||
    approval.publicInferenceAllowed !== true ||
    typeof approval.rightsBasis !== 'string' ||
    !approval.rightsBasis.trim() ||
    approvedUrl.href !== imageUrl.href ||
    typeof approval.sourceImageSha256 !== 'string' ||
    !/^[0-9a-f]{64}$/i.test(approval.sourceImageSha256)
  ) {
    throw new InputError(
      'Catalog item is not verified for public inference and caching',
      403,
      'CATALOG_RIGHTS_UNVERIFIED'
    );
  }
  return approval.sourceImageSha256.toLowerCase();
}

async function download(url: URL, headers: Headers) {
  let response: Response;
  try {
    response = await fetch(url, { headers, redirect: 'manual', signal: AbortSignal.timeout(12000) });
  } catch {
    throw new InputError('Garment image could not be fetched', 400, 'GARMENT_FETCH_FAILED');
  }
  if (!response.ok) throw new InputError('Garment image unavailable', 400, 'GARMENT_FETCH_FAILED');
  const mime = response.headers.get('content-type')?.split(';')[0].trim().toLowerCase();
  if (!['image/png', 'image/jpeg', 'image/webp'].includes(mime || '')) {
    throw new InputError('Unsupported garment format', 415, 'GARMENT_TYPE_UNSUPPORTED');
  }
  return readBounded(response, MAX_GARMENT_BYTES);
}

function checkImage(bytes: Uint8Array) {
  if (!isSupportedImage(bytes))
    throw new InputError('Invalid garment image', 415, 'GARMENT_TYPE_UNSUPPORTED');
}

function verified(
  garment: RequestedGarment,
  sha256: string,
  load: () => Promise<Uint8Array>
): ResolvedGarment {
  return {
    ...garment,
    sha256,
    loadBytes: async () => {
      const bytes = await load();
      checkImage(bytes);
      if ((await sha256Hex(bytes)) !== sha256) {
        throw new InputError('Catalog photo changed', 403, 'CATALOG_RIGHTS_UNVERIFIED');
      }
      return bytes;
    },
  };
}

// Cache identities are derived from verified content, never from a client-provided hash.
// Only the pinned first-party SKU manifest and private R2 grants permit sharing.
export async function resolveGarments(
  requested: RequestedGarment[],
  env: Env,
  userId: string,
  authorization: string
): Promise<ResolvedGarment[]> {
  const hosts = allowedGarmentHosts(env.SUPABASE_URL, env.GARMENT_URL_HOST_ALLOWLIST);
  return Promise.all(
    requested.map(async (garment): Promise<ResolvedGarment> => {
      const { id, source, imageUrl } = garment;
      if (source === 'catalog' && Object.hasOwn(basics, id)) {
        const basic = basics[id as keyof typeof basics];
        const categoryMatches =
          basic.category === garment.category ||
          (basic.category === 'layer' && garment.category === 'tops');
        if (imageUrl !== `asset://${id}` || !categoryMatches) {
          throw new InputError('Mismatched first-party SKU', 403, 'CATALOG_RIGHTS_UNVERIFIED');
        }
        return verified(garment, basic.sha256, async () => {
          const object = await env.MANNEQUIN_BANK.get(`catalog-tryon/basics/v1/${id}.png`);
          if (!object || object.size > MAX_GARMENT_BYTES)
            throw new InputError('Sample unavailable', 404, 'GARMENT_FETCH_FAILED');
          return new Uint8Array(await object.arrayBuffer());
        });
      }

      let bytes: Uint8Array;
      if (source === 'user' && /^data:image\/(jpeg|png|webp);base64,/.test(imageUrl)) {
        try {
          bytes = Uint8Array.fromBase64(imageUrl.slice(imageUrl.indexOf(',') + 1));
        } catch {
          throw new InputError('Invalid inline image');
        }
        if (bytes.byteLength > MAX_GARMENT_BYTES)
          throw new InputError('Garment too large', 413, 'GARMENT_TOO_LARGE');
      } else {
        const url = validateGarmentUrl(imageUrl, hosts);
        const headers = new Headers({ accept: 'image/png,image/jpeg,image/webp' });
        if (source === 'catalog') {
          const digest = await validateCatalogApproval(env, garment, url);
          return verified(garment, digest, () => download(url, headers));
        }
        const path = url.pathname.match(
          /^\/storage\/v1\/(?:object|render\/image)\/(?:authenticated|sign|public)\/wardrobe-images\/([^/]+)\/(.+)$/
        );
        let pathOwner = '';
        if (path) {
          try {
            pathOwner = decodeURIComponent(path[1]);
          } catch {
            pathOwner = '';
          }
        }
        if (
          url.origin !== new URL(env.SUPABASE_URL).origin ||
          !path ||
          pathOwner !== userId ||
          /%(?:2f|5c|25|00)/i.test(path[2])
        ) {
          throw new InputError('Expected your own wardrobe photo', 403, 'GARMENT_NOT_OWNED');
        }
        // Strip signed query parameters and re-check ownership through Storage RLS.
        url.search = '';
        url.pathname = `/storage/v1/object/authenticated/wardrobe-images/${userId}/${path[2]}`;
        headers.set('authorization', authorization);
        headers.set('apikey', env.SUPABASE_ANON_KEY);
        bytes = await download(url, headers);
      }
      checkImage(bytes);
      return { ...garment, sha256: await sha256Hex(bytes), loadBytes: async () => bytes };
    })
  );
}
