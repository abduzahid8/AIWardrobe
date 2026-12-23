import axios, { type AxiosError } from 'axios';
import * as ImageManipulator from 'expo-image-manipulator';
import * as FileSystem from 'expo-file-system/legacy';
import { resolvePendingWardrobeImage } from './pendingWardrobeMedia';
import { randomUUID } from 'expo-crypto';
import Config from '../config/env';
import { supabase } from '../../lib/supabase';
import { authEvents } from '../../store/authEvents';
import { ExpoImage } from '../components/MediaImage';
import { BUCKET_PATTERN, validSpec, outfitPasses } from './mannequinFit';
import { repairGluedQuerySeparator, getMediumImageUrl } from '../utils/imageUrl';
import { wardrobeMediaReference } from './wardrobeMedia';
import type { ClothingItem } from '../types/domain';
import type {
  MannequinViews,
  GarmentFitIntent,
  GarmentTryOnInput,
  MultiGarmentTryOnRequest,
  MultiGarmentTryOnResult,
  TryOnGarmentSlot,
} from '../types/mannequin';

export const MANNEQUIN_MAX_PHOTO_WIDTH = 768;
export const MANNEQUIN_MAX_PHOTO_HEIGHT = 1024;
export const MANNEQUIN_JPEG_QUALITY = 0.85;
export const MANNEQUIN_GARMENT_JPEG_QUALITY = 0.88;

function normalizeBaseUrl(url: string | undefined): string {
  if (!url || typeof url !== 'string') return '';
  return url.trim().replace(/\/+$/, '');
}

function buildEdgeHeaders(baseHeaders: Record<string, string>): Record<string, string> {
  const anonKey = Config.supabase?.anonKey?.trim();
  if (!anonKey || baseHeaders.apikey || baseHeaders.Apikey) {
    return baseHeaders;
  }
  return {
    ...baseHeaders,
    apikey: anonKey,
  };
}

function isTimeoutError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const code = (err as { code?: string }).code;
  const msg = err instanceof Error ? err.message : '';
  return code === 'ECONNABORTED' || code === 'ETIMEDOUT' || /timeout/i.test(msg);
}

export interface NormalizePhotoResult {
  uri: string;
  base64: string;
  dataUri: string;
  width: number;
  height: number;
}

export class MannequinServiceError extends Error {
  status?: number;
  code?: string;

  constructor(message: string, status?: number, code?: string) {
    super(message);
    this.name = 'MannequinServiceError';
    this.status = status;
    this.code = code;
  }
}

function extractHttpStatus(err: unknown): number | undefined {
  if (axios.isAxiosError(err)) {
    return (err as AxiosError).response?.status;
  }
  if (err && typeof err === 'object' && 'response' in err) {
    const resp = (err as { response?: { status?: number } }).response;
    return resp?.status;
  }
  return undefined;
}

function extractErrorPayload(err: unknown): { message?: string; code?: string } {
  if (err && typeof err === 'object' && 'response' in err) {
    const data = (err as { response?: { data?: { error?: string; message?: string; code?: string } } })
      .response?.data;
    if (data && typeof data === 'object') {
      return {
        message:
          typeof data.error === 'string'
            ? data.error
            : typeof data.message === 'string'
              ? data.message
              : undefined,
        code: typeof data.code === 'string' ? data.code : undefined,
      };
    }
  }
  if (err instanceof Error) {
    return { message: err.message };
  }
  return {};
}

// Only remove temporary copies we created. A picker or wardrobe source can
// point to an original file and must never be deleted here.
async function normalizeImage(uri: string, garment: boolean): Promise<NormalizePhotoResult> {
  if (!uri) throw new MannequinServiceError('Image required.', 400, 'invalid_input');
  const format = ImageManipulator.SaveFormat.JPEG;
  const options = {
    compress: garment ? MANNEQUIN_GARMENT_JPEG_QUALITY : MANNEQUIN_JPEG_QUALITY,
    format,
    base64: true,
  };
  const generated = new Set<string>();
  try {
    let result = await ImageManipulator.manipulateAsync(
      uri,
      [{ resize: { width: MANNEQUIN_MAX_PHOTO_WIDTH } }],
      options
    );
    generated.add(result.uri);
    if (result.height > MANNEQUIN_MAX_PHOTO_HEIGHT) {
      result = await ImageManipulator.manipulateAsync(
        result.uri,
        [{ resize: { height: MANNEQUIN_MAX_PHOTO_HEIGHT } }],
        options
      );
      generated.add(result.uri);
    }
    if (!result.base64) throw new Error('No image data');
    return {
      uri,
      width: result.width,
      height: result.height,
      base64: result.base64,
      dataUri: 'data:image/jpeg;base64,' + result.base64,
    };
  } catch {
    if (uri.startsWith('data:image/'))
      return { uri, base64: uri.split(',')[1] || '', dataUri: uri, width: 0, height: 0 };
    throw new MannequinServiceError('Could not prepare your image.', 422, 'normalization_failed');
  } finally {
    for (const copy of generated) {
      if (copy !== uri && FileSystem.cacheDirectory && copy?.startsWith(FileSystem.cacheDirectory)) {
        await FileSystem.deleteAsync(copy, { idempotent: true });
      }
    }
  }
}

export const normalizeGarmentForTryOn = (uri: string) => normalizeImage(uri, true);

export function sanitizeGarmentId(rawId: string, fallbackIndex: number): string {
  const cleaned = String(rawId || '')
    .trim()
    .replace(/[^a-zA-Z0-9._-]/g, '_')
    .slice(0, 128);
  return cleaned || `garment_${fallbackIndex}`;
}

export function isSafeRemoteGarmentUrl(raw: string): string | null {
  if (typeof raw !== 'string') return null;
  const repaired = repairGluedQuerySeparator(raw.trim());
  if (!repaired) return null;
  let parsed: URL;
  try {
    parsed = new URL(repaired);
  } catch {
    return null;
  }
  if (parsed.protocol !== 'https:') return null;
  if (parsed.username || parsed.password) return null;
  if (parsed.port && parsed.port !== '443') return null;
  const host = parsed.hostname.toLowerCase();
  if (!host) return null;
  if (
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host.endsWith('.internal')
  ) {
    return null;
  }
  if (host.startsWith('[') || host.includes(':')) return null;
  if (/^\d+(?:\.\d+)*$/.test(host) || /^0x[0-9a-f]+$/i.test(host)) return null;
  return parsed.toString();
}

export async function prepareRemoteGarmentDataUri(rawUrl: string): Promise<string> {
  const safeUrl = isSafeRemoteGarmentUrl(rawUrl);
  if (!safeUrl) {
    throw new MannequinServiceError('This photo is unavailable for try-on.', 400, 'INVALID_INPUT');
  }
  const optimized = getMediumImageUrl(safeUrl) || safeUrl;
  const candidates = optimized !== safeUrl ? [optimized, safeUrl] : [safeUrl];

  if (!FileSystem.cacheDirectory || typeof FileSystem.downloadAsync !== 'function') {
    return (await normalizeGarmentForTryOn(candidates[0])).dataUri;
  }

  for (const candidateUrl of candidates) {
    const tempFileUri = `${FileSystem.cacheDirectory}tryon-garment-${randomUUID()}.img`;
    const formatNegotiated =
      /^https:\/\/[^/?#]+\/[^?#]*\/f_auto(?:,|\/)/i.test(candidateUrl) ||
      /^https:\/\/[^/?#]+\/[^?#]*\.jpe?g(?:[?#]|$)/i.test(candidateUrl);
    const headers = {
      Accept: formatNegotiated ? 'image/jpeg' : 'image/jpeg,image/png,image/webp,*/*',
    };
    try {
      const downloaded = await FileSystem.downloadAsync(candidateUrl, tempFileUri, { headers });
      if (!downloaded || downloaded.status < 200 || downloaded.status >= 300) {
        continue;
      }
      const normalized = await normalizeGarmentForTryOn(downloaded.uri || tempFileUri);
      return normalized.dataUri;
    } catch {
      // Try next candidate URL if optimized CDN variant failed.
    } finally {
      await FileSystem.deleteAsync(tempFileUri, { idempotent: true }).catch(() => undefined);
    }
  }

  throw new MannequinServiceError('This photo is unavailable for try-on.', 422, 'INVALID_INPUT');
}

const CATEGORY_SLOT_ALIASES: Record<string, TryOnGarmentSlot> = {
  top: 'top',
  tops: 'top',
  upper_body: 'top',
  layer: 'layer',
  outerwear: 'layer',
  coat: 'layer',
  jacket: 'layer',
  bottom: 'bottom',
  bottoms: 'bottom',
  lower_body: 'bottom',
  dress: 'dress',
  dresses: 'dress',
  shoes: 'shoes',
  footwear: 'shoes',
  accessory: 'accessory',
  accessories: 'accessory',
  other: 'accessory',
};

const SHOE_KEYWORD_RE =
  /\b(shoe|shoes|sneaker|sneakers|loafer|loafers|boot|boots|heel|heels|sandal|sandals|derby|derbies|trainer|trainers|mule|mules|moccasin|moccasins|oxford(?!\s+(?:shirt|shirts|button|collar|cloth|weave|polo)))\b/;
const DRESS_KEYWORD_RE =
  /\b(dress(?!\s+(?:shirt|shirts|pant|pants|trouser|trousers|shoe|shoes|sock|socks|belt|coat))|dresses|gown|jumpsuit|romper)\b/;
const LAYER_KEYWORD_RE =
  /\b(jacket|coat|blazer|cardigan|hoodie|trench|parka|overcoat|vest|gilet|outerwear|layer|anorak|bomber|peacoat|windbreaker)\b/;
const BOTTOM_KEYWORD_RE =
  /\b(pant|pants|trouser|trousers|jean|jeans|chino|chinos|short|shorts|skirt|legging|leggings|slack|slacks|jogger|joggers|culotte|culottes)\b/;
const ACCESSORY_KEYWORD_RE =
  /\b(hat|cap|beanie|scarf|belt|bag|handbag|tote|backpack|watch|sunglass|sunglasses|glasses|tie|pocket\s+square|wallet|jewelry|jewellery)\b/;

/**
 * Map a ClothingItem / generic garment category & subCategory onto a TryOnGarmentSlot.
 * Normalizes explicit category/subCategory schema aliases before falling back to name keywords.
 */
export function mapCategoryToTryOnSlot(
  category?: string,
  subCategory?: string,
  name?: string
): TryOnGarmentSlot {
  const normCategory = (category || '').trim().toLowerCase();
  const normSubCategory = (subCategory || '').trim().toLowerCase();
  const normName = (name || '').trim().toLowerCase();

  const catSlot = normCategory ? CATEGORY_SLOT_ALIASES[normCategory] : undefined;
  const subSlot = normSubCategory ? CATEGORY_SLOT_ALIASES[normSubCategory] : undefined;

  // Specific subCategory overrides generic 'top'/'other' buckets (e.g. category='top', subCategory='jacket')
  if (subSlot && (!catSlot || normCategory === 'other' || (catSlot === 'top' && subSlot === 'layer'))) {
    return subSlot;
  }
  if (catSlot) {
    // Refine generic 'top'/'upper_body' when subCategory or name explicitly describes outerwear
    if (catSlot === 'top' && LAYER_KEYWORD_RE.test(`${normSubCategory} ${normName}`)) {
      return 'layer';
    }
    // Allow keyword refinement when category is 'other' and subCategory wasn't an explicit alias
    if (normCategory === 'other') {
      const subText = `${normSubCategory} ${normName}`.trim();
      if (SHOE_KEYWORD_RE.test(subText)) return 'shoes';
      if (DRESS_KEYWORD_RE.test(subText)) return 'dress';
      if (LAYER_KEYWORD_RE.test(subText)) return 'layer';
      if (BOTTOM_KEYWORD_RE.test(subText)) return 'bottom';
    }
    return catSlot;
  }

  const combined = `${normCategory} ${normSubCategory} ${normName}`;
  if (SHOE_KEYWORD_RE.test(combined)) return 'shoes';
  if (DRESS_KEYWORD_RE.test(combined)) return 'dress';
  if (LAYER_KEYWORD_RE.test(combined)) return 'layer';
  if (BOTTOM_KEYWORD_RE.test(combined)) return 'bottom';
  if (ACCESSORY_KEYWORD_RE.test(combined)) return 'accessory';
  return 'top';
}

/**
 * Convert Wardrobe `ClothingItem` objects into `GarmentTryOnInput[]` for server rendering.
 */
export function clothingItemsToGarmentInputs(
  items: ReadonlyArray<
    Pick<ClothingItem, 'id' | 'name' | 'category' | 'subCategory' | 'imageUrl' | 'thumbnailUrl'> & {
      fitIntent?: GarmentFitIntent;
    }
  >
): GarmentTryOnInput[] {
  const result: GarmentTryOnInput[] = [];
  for (const item of items) {
    const imageUri = item.imageUrl || item.thumbnailUrl;
    if (!imageUri) continue;
    result.push({
      id: item.id,
      name: item.name || item.subCategory || item.category,
      slot: mapCategoryToTryOnSlot(item.category, item.subCategory, item.name),
      imageUri,
      category: item.category,
      subCategory: item.subCategory,
      fitIntent: item.fitIntent,
    });
  }
  return result;
}

type Action = 'resolve' | 'render' | 'start' | 'poll';
const paths: Record<'resolve' | 'render' | 'start', string> = {
  resolve: '/api/mannequin/resolve',
  render: '/api/tryon/render',
  start: '/api/tryon/render',
};

const TRYON_START_TIMEOUT_MS = 30_000;
const TRYON_POLL_TIMEOUT_MS = 25_000;
const TRYON_ASYNC_TOTAL_DEADLINE_MS = 180_000;
const DEFAULT_TRYON_POLL_INTERVAL_MS = 3_000;

interface AsyncTryOnPollResponse extends Partial<MultiGarmentTryOnResult> {
  status?: 'pending' | 'completed';
  jobToken?: string;
  retryAfterMs?: number;
}

function clampPollDelayMs(retryAfterMs: unknown): number {
  if (typeof retryAfterMs === 'number' && Number.isFinite(retryAfterMs)) {
    return Math.min(10_000, Math.max(500, Math.round(retryAfterMs)));
  }
  return DEFAULT_TRYON_POLL_INTERVAL_MS;
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function currentOwner() {
  const id = (await supabase.auth.getSession()).data.session?.user.id;
  if (!id) throw new MannequinServiceError('Sign in to use the fitting room.', 401);
  return id;
}

async function post<T>(
  action: Action,
  payload: Record<string, unknown>,
  owner?: string,
  timeoutOverrideMs?: number
): Promise<T> {
  const session = (await supabase.auth.getSession()).data.session;
  if (owner && owner !== session?.user.id)
    throw new MannequinServiceError('Account changed.', 401, 'account_changed');
  if (!session?.access_token) throw new MannequinServiceError('Sign in to use the fitting room.', 401);
  const headers: Record<string, string> = {
    Authorization: 'Bearer ' + session.access_token,
    'Content-Type': 'application/json',
  };
  if (action === 'render' || action === 'start') headers['Idempotency-Key'] = String(payload.requestId);
  const express = normalizeBaseUrl(Config.api.url);
  const edge = normalizeBaseUrl(Config.supabase.url);
  const worker = normalizeBaseUrl(Config.api.tryonWorkerUrl);
  const edgeEndpoint = edge && !edge.includes('placeholder.supabase.co') ? edge + '/functions/v1/mannequin-tryon' : '';
  const isLocalExpress = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?(\/|$)/i.test(express);
  // A timed-out POST might already have allocated GPU time. Only missing routes
  // can fail over. Both transports carry the same idempotency key.
  let targets: string[];
  if (action === 'poll') {
    targets = edgeEndpoint ? [edgeEndpoint] : [];
  } else {
    const direct =
      action === 'resolve' && worker ? worker + '/v1/mannequin/resolve' : express && express + paths[action];
    targets =
      (action === 'render' || action === 'start') && !isLocalExpress && edgeEndpoint
        ? [edgeEndpoint, ...(direct ? [direct] : [])]
        : [...(direct ? [direct] : []), ...(edgeEndpoint ? [edgeEndpoint] : [])];
  }
  for (const [index, endpoint] of targets.entries()) {
    const isEdge = endpoint === edgeEndpoint;
    const timeout =
      timeoutOverrideMs ??
      (action === 'resolve'
        ? 15000
        : action === 'poll'
          ? TRYON_POLL_TIMEOUT_MS
          : action === 'start'
            ? isEdge
              ? TRYON_START_TIMEOUT_MS
              : 935000
            : 935000);
    try {
      const res = await axios.post<T>(endpoint, isEdge ? { action, ...payload } : payload, {
        headers: isEdge ? buildEdgeHeaders(headers) : headers,
        timeout,
      });
      if ((await supabase.auth.getSession()).data.session?.user.id !== session.user.id) {
        throw new MannequinServiceError('Account changed.', 401, 'account_changed');
      }
      return res.data;
    } catch (err) {
      if (err instanceof MannequinServiceError) throw err;
      const status = extractHttpStatus(err);
      const { code, message } = extractErrorPayload(err);
      if ((status === 404 || status === 410) && !code && index + 1 < targets.length) continue;
      if (isTimeoutError(err))
        throw new MannequinServiceError('The request timed out. Please check again later.', 504, 'timeout');
      throw new MannequinServiceError(message || 'The fitting room is unavailable.', status || 503, code);
    }
  }
  throw new MannequinServiceError('Mannequin API unavailable.', 503);
}

export function viewUrls(bucketId: string): MannequinViews {
  if (!BUCKET_PATTERN.test(bucketId)) throw new MannequinServiceError('Invalid mannequin.', 400);
  const base = normalizeBaseUrl(Config.api.tryonWorkerUrl) + '/v1/mannequin/assets/' + bucketId + '/';
  return {
    frontUrl: base + 'front_rgb.png',
    left34Url: base + 'left34_rgb.png',
    right34Url: base + 'right34_rgb.png',
  };
}

export function optionalViewUrls(bucketId: string): Pick<MannequinViews, 'sideUrl' | 'backUrl'> {
  if (!BUCKET_PATTERN.test(bucketId)) throw new MannequinServiceError('Invalid mannequin.', 400);
  const base = normalizeBaseUrl(Config.api.tryonWorkerUrl) + '/v1/mannequin/assets/' + bucketId + '/';
  return {
    sideUrl: base + 'side_rgb.png',
    backUrl: base + 'back_rgb.png',
  };
}

const MANNEQUIN_RESOLVE_TTL_MS = 15 * 60 * 1000;
const resolvedMannequinCache = new Map<string, { views: MannequinViews; fetchedAt: number }>();
const resolveInflight = new Map<string, Promise<MannequinViews>>();

authEvents.onLogout(() => {
  resolvedMannequinCache.clear();
  resolveInflight.clear();
});

export function getCachedResolvedMannequin(
  owner: string | undefined,
  mannequinBucketId: string
): MannequinViews | undefined {
  if (!owner || !mannequinBucketId) return undefined;
  const key = `${owner}:${mannequinBucketId}`;
  const entry = resolvedMannequinCache.get(key);
  if (!entry) return undefined;
  if (Date.now() - entry.fetchedAt >= MANNEQUIN_RESOLVE_TTL_MS) {
    resolvedMannequinCache.delete(key);
    return undefined;
  }
  return entry.views;
}

export function __resetMannequinResolveCacheForTests(): void {
  resolvedMannequinCache.clear();
  resolveInflight.clear();
}

export async function resolveMannequin(mannequinBucketId: string): Promise<MannequinViews> {
  const expected = viewUrls(mannequinBucketId);
  const extras = optionalViewUrls(mannequinBucketId);
  const owner = await currentOwner();
  const cacheKey = `${owner}:${mannequinBucketId}`;
  const cached = getCachedResolvedMannequin(owner, mannequinBucketId);
  if (cached) return cached;

  const inflight = resolveInflight.get(cacheKey);
  if (inflight) return inflight;

  const request = (async () => {
    const views = await post<MannequinViews & { mannequinBucketId: string }>(
      'resolve',
      { mannequinBucketId },
      owner
    );
    if (
      views?.mannequinBucketId !== mannequinBucketId ||
      (['frontUrl', 'left34Url', 'right34Url'] as const).some((k) => expected[k] !== views[k])
    ) {
      throw new MannequinServiceError('Unexpected mannequin views.', 502);
    }
    const result: MannequinViews = { ...expected };
    if (views.sideUrl) {
      if (views.sideUrl !== extras.sideUrl) throw new MannequinServiceError('Unexpected mannequin views.', 502);
      result.sideUrl = extras.sideUrl;
    }
    if (views.backUrl) {
      if (views.backUrl !== extras.backUrl) throw new MannequinServiceError('Unexpected mannequin views.', 502);
      result.backUrl = extras.backUrl;
    }
    if (authEvents.canApplyToUser(owner)) {
      resolvedMannequinCache.set(cacheKey, { views: result, fetchedAt: Date.now() });
    }
    return result;
  })();

  resolveInflight.set(cacheKey, request);
  try {
    return await request;
  } finally {
    resolveInflight.delete(cacheKey);
  }
}

export async function prefetchMannequinViews(mannequinBucketId: string): Promise<void> {
  try {
    if (!mannequinBucketId) return;
    const views = await resolveMannequin(mannequinBucketId);
    if (views?.frontUrl && typeof ExpoImage?.prefetch === 'function') {
      await ExpoImage.prefetch([views.frontUrl], 'memory-disk');
    }
  } catch {
    // Best-effort prewarm; never throw.
  }
}

export function isTryOnResult(url: string, bucketId: string) {
  const prefix = normalizeBaseUrl(Config.api.tryonWorkerUrl) + '/v1/tryon/results/';
  const parts = url.startsWith(prefix) ? url.slice(prefix.length).split('/') : [];
  return (
    parts.length === 3 &&
    ['catalog', 'private'].includes(parts[0]) &&
    parts[1] === bucketId &&
    /^[0-9a-f]{64}\.webp$/.test(parts[2])
  );
}

export async function renderMultiGarmentOutfit(input: MultiGarmentTryOnRequest) {
  if (!validSpec(input.mannequinSpec) || input.photoProcessingConsent !== true) {
    throw new MannequinServiceError('Select a mannequin and allow draping first.', 400);
  }
  const owner = await currentOwner();
  const mannequinBucketId = input.mannequinSpec.mannequinBucketId;
  const garments = await Promise.all(
    outfitPasses(input.garments).map(async ({ id, name, slot, imageUri, source, garmentPhotoType }, idx) => {
      const sanitizedId = sanitizeGarmentId(id, idx);
      let resolvedSource: 'user' | 'catalog' = source || 'user';
      if (imageUri.startsWith('asset://')) {
        resolvedSource = 'catalog';
      } else if (imageUri.startsWith('file://')) {
        const local = resolvePendingWardrobeImage(imageUri, owner);
        if (!local)
          throw new MannequinServiceError(
            'Wardrobe image belongs to another account.',
            403,
            'GARMENT_NOT_OWNED'
          );
        imageUri = (await normalizeGarmentForTryOn(local)).dataUri;
        resolvedSource = 'user';
      } else if (imageUri.startsWith('data:image/')) {
        imageUri = (await normalizeGarmentForTryOn(imageUri)).dataUri;
        resolvedSource = 'user';
      } else if (wardrobeMediaReference(imageUri)?.owner === owner) {
        resolvedSource = 'user';
      } else {
        resolvedSource = 'user';
        imageUri = await prepareRemoteGarmentDataUri(imageUri);
      }
      return {
        id: sanitizedId,
        ...(name ? { name } : {}),
        slot,
        imageUri,
        source: resolvedSource,
        garmentPhotoType: garmentPhotoType ?? (resolvedSource === 'user' ? 'auto' : 'flat-lay'),
      };
    })
  );
  if (!garments.length) throw new MannequinServiceError('Choose a garment.', 400);
  const renderPayload: Record<string, unknown> = {
    requestId: randomUUID(),
    mannequinBucketId,
    photoProcessingConsent: true,
    garments,
    numTimesteps: input.numTimesteps ?? 4,
    ...(input.angle ? { angle: input.angle } : {}),
    ...(input.fitIntent ? { fitIntent: input.fitIntent } : {}),
    ...(input.tuckPolicy ? { tuckPolicy: input.tuckPolicy } : {}),
  };

  let result: MultiGarmentTryOnResult;
  try {
    const startRes = await post<AsyncTryOnPollResponse>('start', renderPayload, owner);
    if (startRes?.status === 'pending' && typeof startRes.jobToken === 'string' && startRes.jobToken) {
      const pollStartedAt = Date.now();
      let currentToken = startRes.jobToken;
      let retryAfterMs = clampPollDelayMs(startRes.retryAfterMs);
      let completed: AsyncTryOnPollResponse | null = null;
      while (!completed) {
        const remainingBeforeSleep = TRYON_ASYNC_TOTAL_DEADLINE_MS - (Date.now() - pollStartedAt);
        if (remainingBeforeSleep <= 0) {
          throw new MannequinServiceError(
            'The request timed out. Please check again later.',
            504,
            'timeout'
          );
        }
        await sleepMs(Math.min(retryAfterMs, remainingBeforeSleep));
        const remainingForPoll = TRYON_ASYNC_TOTAL_DEADLINE_MS - (Date.now() - pollStartedAt);
        if (remainingForPoll <= 0) {
          throw new MannequinServiceError(
            'The request timed out. Please check again later.',
            504,
            'timeout'
          );
        }
        const pollRes = await post<AsyncTryOnPollResponse>(
          'poll',
          { jobToken: currentToken },
          owner,
          Math.min(TRYON_POLL_TIMEOUT_MS, remainingForPoll)
        );
        if (pollRes?.status === 'pending') {
          if (typeof pollRes.jobToken === 'string' && pollRes.jobToken) {
            currentToken = pollRes.jobToken;
          }
          retryAfterMs = clampPollDelayMs(pollRes.retryAfterMs);
          continue;
        }
        completed = pollRes;
      }
      result = completed as MultiGarmentTryOnResult;
    } else {
      result = startRes as MultiGarmentTryOnResult;
    }
  } catch (err) {
    if (
      err instanceof MannequinServiceError &&
      err.status === 400 &&
      !err.code &&
      err.message.trim().toLowerCase() === 'invalid action'
    ) {
      result = await post<MultiGarmentTryOnResult>('render', renderPayload, owner);
    } else {
      throw err;
    }
  }

  const resultUrl = result?.resultUrl || result?.resultImage;
  if (!result?.success || typeof resultUrl !== 'string' || !isTryOnResult(resultUrl, mannequinBucketId)) {
    throw new MannequinServiceError('Invalid try-on result.', 502);
  }
  return { ...result, resultUrl, resultImage: resultUrl };
}

type TranslateFn = (key: string, opts?: Record<string, unknown>) => string;

function localizedFallback(t: TranslateFn | undefined, key: string, fallback: string): string {
  if (!t) return fallback;
  const translated = t(key, { defaultValue: fallback });
  return translated && translated !== key ? translated : fallback;
}

export function isTryOnLimitError(error: unknown): boolean {
  return (
    error instanceof MannequinServiceError &&
    ((error.status === 429 && error.code === 'DAILY_QUOTA_EXCEEDED') ||
      (error.status === 403 &&
        error.code !== 'GARMENT_NOT_OWNED' &&
        error.code !== 'CATALOG_RIGHTS_UNVERIFIED'))
  );
}

export function tryOnMessage(error: unknown, t?: TranslateFn): string {
  if (error instanceof MannequinServiceError) {
    if (error.status === 429) {
      if (error.code === 'MONTHLY_BUDGET_EXCEEDED')
        return localizedFallback(
          t,
          'mannequinTryOn.errors.monthlyBudgetExceeded',
          'The monthly try-on budget is used up. Saved looks are still available.'
        );
      if (error.code === 'DAILY_QUOTA_EXCEEDED')
        return localizedFallback(
          t,
          'mannequinTryOn.errors.dailyQuotaExceeded',
          'Daily limit reached. New outfits reset at midnight UTC. You can still view cached outfits.'
        );
      return localizedFallback(
        t,
        'mannequinTryOn.errors.rateLimited',
        'Too many requests. Wait a minute and try again.'
      );
    }
    if (error.code === 'FRONT_RENDER_REQUIRED') {
      return localizedFallback(
        t,
        'mannequinTryOn.errors.frontRenderRequired',
        'Render the front view first before switching angles.'
      );
    }
    if (
      error.code === 'CATALOG_RIGHTS_UNVERIFIED' ||
      error.code === 'GARMENT_NOT_OWNED' ||
      error.code === 'INVALID_INPUT'
    ) {
      return localizedFallback(
        t,
        'mannequinTryOn.errors.garmentUnavailable',
        'This photo is unavailable for try-on. Choose a studio sample or a photo from your wardrobe.'
      );
    }
    if (error.code === 'timeout' || error.status === 504) {
      return localizedFallback(
        t,
        'mannequinTryOn.errors.timeout',
        'The request timed out. Please try again.'
      );
    }
    if (error.status === 403)
      return localizedFallback(
        t,
        'mannequinTryOn.errors.requiresPremium',
        'Try-on requires Premium or an active trial.'
      );
    if (error.status === 401)
      return localizedFallback(
        t,
        'mannequinTryOn.errors.signInRequired',
        'Sign in again to use the fitting room.'
      );
  }
  return error instanceof Error
    ? error.message
    : localizedFallback(t, 'mannequinTryOn.errors.unavailable', 'Try-on is unavailable right now.');
}
