import { sha256Hex } from './crypto';
import { InputError } from './ssrf';
import type { GarmentCategory, GarmentPhotoType, RequestedGarment, ResolvedGarment } from './garments';

export const BUCKET_ID_RE = /^m_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$/;
export const RENDER_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
export const MODEL_VERSION = 'flux2-klein-4b@e7b7dc27f91deacad38e78976d1f2b499d76a294';

export type TryOnAngle = 'front' | 'left34' | 'side' | 'back';
export type FitIntent = 'auto' | 'slim' | 'regular' | 'relaxed' | 'oversized';
export type TuckPolicy = 'auto' | 'tucked' | 'untucked';

export interface TryOnInput {
  requestId: string;
  mannequinBucketId: string;
  mode: 'studio';
  photoProcessingConsent: true;
  numTimesteps: number;
  angle: TryOnAngle;
  fitIntent: FitIntent;
  tuckPolicy: TuckPolicy;
  garments: RequestedGarment[];
}

export async function parseTryOnInput(value: unknown): Promise<TryOnInput> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new InputError('JSON request body must be an object');
  }
  const body = value as Record<string, unknown>;
  if (body.mode === 'personal' || body.action === 'derive') {
    throw new InputError('Personal mode and body derivation have been removed', 410, 'FEATURE_REMOVED');
  }
  if (typeof body.mannequinBucketId === 'string' && (body.mannequinBucketId.startsWith('f_') || body.mannequinBucketId === 'personal')) {
    throw new InputError('Female and personal mannequins have been removed', 410, 'FEATURE_REMOVED');
  }
  if (typeof body.requestId !== 'string' || !RENDER_ID_RE.test(body.requestId)) {
    throw new InputError('requestId must be a UUID');
  }
  if (typeof body.mannequinBucketId !== 'string' || !BUCKET_ID_RE.test(body.mannequinBucketId)) {
    throw new InputError('mannequinBucketId is invalid');
  }
  if (body.mode !== undefined && body.mode !== 'studio') {
    throw new InputError('mode must be studio');
  }
  if (body.photoProcessingConsent !== true) {
    throw new InputError('Explicit photoProcessingConsent is required');
  }
  const steps = body.numTimesteps === undefined ? 4 : body.numTimesteps;
  if (typeof steps !== 'number' || !Number.isInteger(steps) || steps < 4 || steps > 20) {
    throw new InputError('numTimesteps must be an integer from 4 to 20');
  }
  const rawAngle = body.angle === undefined ? 'front' : body.angle === 'three_quarter' ? 'left34' : body.angle;
  if (rawAngle !== 'front' && rawAngle !== 'left34' && rawAngle !== 'side' && rawAngle !== 'back') {
    throw new InputError('angle must be front, left34, three_quarter, side, or back');
  }
  const fitIntent = body.fitIntent === undefined ? 'auto' : body.fitIntent;
  if (
    fitIntent !== 'auto' &&
    fitIntent !== 'slim' &&
    fitIntent !== 'regular' &&
    fitIntent !== 'relaxed' &&
    fitIntent !== 'oversized'
  ) {
    throw new InputError('fitIntent must be auto, slim, regular, relaxed, or oversized');
  }
  const tuckPolicy = body.tuckPolicy === undefined ? 'auto' : body.tuckPolicy;
  if (tuckPolicy !== 'auto' && tuckPolicy !== 'tucked' && tuckPolicy !== 'untucked') {
    throw new InputError('tuckPolicy must be auto, tucked, or untucked');
  }
  if (!Array.isArray(body.garments) || body.garments.length < 1 || body.garments.length > 4) {
    throw new InputError('garments must contain one to four items');
  }
  const garments: RequestedGarment[] = [];
  const categories = new Set<GarmentCategory>();
  for (const raw of body.garments) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new InputError('Each garment must be an object');
    }
    const item = raw as Record<string, unknown>;
    const category = item.category;
    if (
      category !== 'bottoms' &&
      category !== 'tops' &&
      category !== 'layer' &&
      category !== 'shoes' &&
      category !== 'one-pieces'
    ) {
      throw new InputError('Only bottoms, tops, layer, shoes, and one-pieces are supported');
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
    let name: string | undefined;
    if (item.name !== undefined && item.name !== null) {
      if (typeof item.name !== 'string') {
        throw new InputError('Garment name must be a string');
      }
      const sanitized = item.name
        .replace(/[^a-zA-Z0-9\s-]+/g, ' ')
        .replace(/\s+/g, ' ')
        .trim()
        .slice(0, 48)
        .trim();
      if (sanitized) name = sanitized;
    }
    garments.push({
      id: item.id,
      ...(name ? { name } : {}),
      category,
      source,
      imageUrl: item.imageUrl,
      garmentPhotoType: photoType,
    });
  }
  if (categories.has('one-pieces') && (categories.has('tops') || categories.has('bottoms'))) {
    throw new InputError('one-pieces cannot be combined with tops or bottoms');
  }
  garments.sort((a, b) => categoryOrder(a.category) - categoryOrder(b.category));
  return {
    requestId: body.requestId,
    mannequinBucketId: body.mannequinBucketId,
    mode: 'studio',
    photoProcessingConsent: true,
    numTimesteps: steps,
    angle: rawAngle,
    fitIntent,
    tuckPolicy,
    garments,
  };
}

function categoryOrder(category: GarmentCategory): number {
  switch (category) {
    case 'bottoms':
    case 'one-pieces':
      return 0;
    case 'tops':
      return 1;
    case 'layer':
      return 2;
    case 'shoes':
      return 3;
  }
}

export async function cacheKeyFor(
  bucketId: string,
  numTimesteps: number,
  garments: ResolvedGarment[],
  mannequinVersion?: string,
  personPhotoSha256?: string,
  options?: {
    angle?: TryOnAngle;
    fitIntent?: FitIntent;
    tuckPolicy?: TuckPolicy;
  }
): Promise<string> {
  const angle = options?.angle ?? 'front';
  const fitIntent = options?.fitIntent ?? 'auto';
  const tuckPolicy = options?.tuckPolicy ?? 'auto';
  const canonical = JSON.stringify({
    model: MODEL_VERSION,
    ...(mannequinVersion ? { mannequinVersion } : {}),
    ...(personPhotoSha256 ? { personPhotoSha256 } : {}),
    bucketId,
    numTimesteps,
    ...(angle !== 'front' ? { angle } : {}),
    ...(fitIntent !== 'auto' ? { fitIntent } : {}),
    ...(tuckPolicy !== 'auto' ? { tuckPolicy } : {}),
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
