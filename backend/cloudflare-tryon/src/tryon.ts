import { sha256Hex } from './crypto';
import { InputError } from './ssrf';
import type { GarmentCategory, GarmentPhotoType, RequestedGarment, ResolvedGarment } from './garments';

export const BUCKET_ID_RE = /^[mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$/;
export const RENDER_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
export const MODEL_VERSION = 'fashn-vton-1.5@b56146615d758bcdfa0af3083b567c459ac8cde5';
export const MAX_PERSONAL_PHOTO_BYTES = 4 * 1024 * 1024;

export interface TryOnInput {
  requestId: string;
  mannequinBucketId: string;
  mode: 'studio' | 'personal';
  personPhotoBytes?: Uint8Array;
  personPhotoSha256?: string;
  photoProcessingConsent: true;
  numTimesteps: number;
  garments: RequestedGarment[];
}

function decodePersonalPhoto(dataUrl: unknown): Uint8Array {
  if (typeof dataUrl !== 'string' || !/^data:image\/(jpeg|png|webp);base64,/.test(dataUrl)) {
    throw new InputError('personPhotoBase64 must be a base64 data URL (JPEG, PNG, or WebP)');
  }
  let bytes: Uint8Array;
  try {
    bytes = Uint8Array.fromBase64(dataUrl.slice(dataUrl.indexOf(',') + 1));
  } catch {
    throw new InputError('personPhotoBase64 is not valid base64');
  }
  if (!bytes.byteLength || bytes.byteLength > MAX_PERSONAL_PHOTO_BYTES) {
    throw new InputError('personPhotoBase64 exceeds the 4 MiB limit', 413, 'PERSON_PHOTO_TOO_LARGE');
  }
  return bytes;
}

export async function parseTryOnInput(value: unknown): Promise<TryOnInput> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new InputError('JSON request body must be an object');
  }
  const body = value as Record<string, unknown>;
  if (typeof body.requestId !== 'string' || !RENDER_ID_RE.test(body.requestId)) {
    throw new InputError('requestId must be a UUID');
  }
  if (typeof body.mannequinBucketId !== 'string' || !BUCKET_ID_RE.test(body.mannequinBucketId)) {
    throw new InputError('mannequinBucketId is invalid');
  }
  const mode = body.mode === undefined ? 'studio' : body.mode;
  if (mode !== 'studio' && mode !== 'personal') {
    throw new InputError('mode must be studio or personal');
  }
  if (body.photoProcessingConsent !== true) {
    throw new InputError('Explicit photoProcessingConsent is required');
  }
  const steps = body.numTimesteps === undefined ? 16 : body.numTimesteps;
  if (typeof steps !== 'number' || !Number.isInteger(steps) || steps < 12 || steps > 20) {
    throw new InputError('numTimesteps must be an integer from 12 to 20');
  }
  let personPhotoBytes: Uint8Array | undefined;
  let personPhotoSha256: string | undefined;
  if (mode === 'personal') {
    personPhotoBytes = decodePersonalPhoto(body.personPhotoBase64);
    personPhotoSha256 = await sha256Hex(personPhotoBytes);
  }
  if (!Array.isArray(body.garments) || body.garments.length < 1 || body.garments.length > 2) {
    throw new InputError('garments must contain one or two items');
  }
  const garments: RequestedGarment[] = [];
  const categories = new Set<GarmentCategory>();
  for (const raw of body.garments) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new InputError('Each garment must be an object');
    }
    const item = raw as Record<string, unknown>;
    const category = item.category;
    if (category !== 'bottoms' && category !== 'tops' && category !== 'one-pieces') {
      throw new InputError('Only bottoms, tops, and one-pieces are supported');
    }
    if (categories.has(category)) throw new InputError('Only one garment per category is supported');
    categories.add(category);
    const photoType: GarmentPhotoType =
      item.garmentPhotoType === undefined ? 'flat-lay' : (item.garmentPhotoType as GarmentPhotoType);
    if (photoType !== 'flat-lay' && photoType !== 'model' && photoType !== 'auto') {
      throw new InputError('garmentPhotoType must be flat-lay, model, or auto');
    }
    if (typeof item.id !== 'string' || !/^[a-zA-Z0-9._-]{1,128}$/.test(item.id)) {
      throw new InputError('Each garment must have a valid id');
    }
    if (
      typeof item.imageUrl !== 'string' ||
      item.imageUrl.length > (item.imageUrl.startsWith('data:') ? 11000000 : 4096)
    ) {
      throw new InputError('Each garment must have an HTTPS imageUrl');
    }
    const source = item.source === undefined ? 'user' : item.source;
    if (source !== 'user' && source !== 'catalog') {
      throw new InputError('Garment source must be user or catalog');
    }
    garments.push({
      id: item.id,
      category,
      source,
      imageUrl: item.imageUrl,
      garmentPhotoType: photoType,
    });
  }
  if (categories.has('one-pieces') && categories.size !== 1) {
    throw new InputError('one-pieces cannot be combined with tops or bottoms');
  }
  garments.sort((a, b) => categoryOrder(a.category) - categoryOrder(b.category));
  return {
    requestId: body.requestId,
    mannequinBucketId: body.mannequinBucketId,
    mode,
    personPhotoBytes,
    personPhotoSha256,
    photoProcessingConsent: true,
    numTimesteps: steps,
    garments,
  };
}

function categoryOrder(category: GarmentCategory): number {
  return category === 'bottoms' || category === 'one-pieces' ? 0 : 1;
}

export async function cacheKeyFor(
  bucketId: string,
  numTimesteps: number,
  garments: ResolvedGarment[],
  mannequinVersion?: string,
  personPhotoSha256?: string
): Promise<string> {
  const canonical = JSON.stringify({
    model: MODEL_VERSION,
    ...(mannequinVersion ? { mannequinVersion } : {}),
    ...(personPhotoSha256 ? { personPhotoSha256 } : {}),
    bucketId,
    numTimesteps,
    garments: garments.map(({ id, source, category, sha256, garmentPhotoType }) => ({
      id: source === 'catalog' ? id : null,
      source,
      category,
      sha256,
      ...(garmentPhotoType && garmentPhotoType !== 'flat-lay' ? { garmentPhotoType } : {}),
    })),
  });
  return sha256Hex(canonical);
}

export async function readR2Object(bucket: R2Bucket, key: string, maxBytes: number): Promise<Uint8Array> {
  const object = await bucket.get(key);
  if (!object)
    throw new InputError('Required mannequin bank asset is missing', 404, 'MANNEQUIN_ASSET_MISSING');
  if (object.size > maxBytes)
    throw new InputError('Mannequin bank asset exceeds size limit', 413, 'BANK_ASSET_TOO_LARGE');
  return new Uint8Array(await object.arrayBuffer());
}

export function cacheObjectKey(
  visibility: 'catalog' | 'private',
  bucketId: string,
  hash: string,
  userId: string
): string {
  return visibility === 'catalog'
    ? `tryon-cache/catalog/v1/${bucketId}/${hash}.webp`
    : `tryon-cache/private/v1/${userId}/${bucketId}/${hash}.webp`;
}

export function resultUrl(
  requestUrl: string,
  visibility: 'catalog' | 'private',
  bucketId: string,
  hash: string
): string {
  return new URL(`/v1/tryon/results/${visibility}/${bucketId}/${hash}.webp`, requestUrl).toString();
}
