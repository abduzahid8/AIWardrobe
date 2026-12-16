/**
 * Mannequin Client Service (R1, R2, R3)
 *
 * Responsibilities:
 *   1. Pre-normalize uploaded photos on-device via `expo-image-manipulator`
 *      (max 768x1024, JPEG compress 0.85, base64: true) before upload.
 *   2. Call Express `POST /api/mannequin/derive` (with Supabase JWT auth header)
 *      to derive `MannequinSpec` via CV (+ optional VLM fusion).
 *   3. Provide a transparent `buildOfflineFallbackMannequinSpec(...)` when the
 *      backend is unreachable — explicitly tagged `derivationMethod: 'fallback_default'`,
 *      `confidence.overall: 'low'`, `score <= 0.35`, and
 *      `unknowns: ['offline_client_fallback_no_pixel_cv']`.
 *   4. Call `POST /api/tryon/render` for high-resolution multi-garment compositing,
 *      with fallback to Supabase Edge proxy `mannequin-tryon` when configured.
 */

import axios, { AxiosError } from 'axios';
import * as ImageManipulator from 'expo-image-manipulator';
import Config from '../config/env';
import { getAuthHeaders } from './ai/shared';
import { authEvents } from '../../store/authEvents';
import useBodyProfileStore, {
  getLegacyAvatarSnapshot,
  selectActiveProfile,
} from '../../store/bodyProfileStore';
import type { BodyProfile, BodyTypeId, GenderOption } from '../types/bodyProfile';
import type { ClothingItem } from '../types/domain';
import type {
  DeriveMannequinRequest,
  DeriveMannequinResponse,
  GarmentFitIntent,
  GarmentTryOnInput,
  MannequinBodyType,
  MannequinGenderPresentation,
  MannequinLandmarks,
  MannequinMeasurementsCm,
  MannequinProportions,
  MannequinSpec,
  MultiGarmentTryOnRequest,
  MultiGarmentTryOnResult,
  TryOnGarmentSlot,
} from '../types/mannequin';

export const MANNEQUIN_MAX_PHOTO_WIDTH = 768;
export const MANNEQUIN_MAX_PHOTO_HEIGHT = 1024;
export const MANNEQUIN_JPEG_QUALITY = 0.85;

const DERIVE_TIMEOUT_MS = 15000;
const RENDER_TIMEOUT_MS = 25000;
const DERIVE_CACHE_MAX = 12;
const RENDER_CACHE_MAX = 24;
const CLIENT_CACHE_TTL_MS = 5 * 60 * 1000;

interface CacheEntry<T> {
  value: T;
  expiresAt: number;
}

const deriveClientCache = new Map<string, CacheEntry<DeriveMannequinClientResponse>>();
const renderClientCache = new Map<string, CacheEntry<MultiGarmentTryOnResult>>();

/** Clear in-memory client derivation & composite render caches (e.g. on logout or in tests). */
export function clearMannequinClientCache(): void {
  deriveClientCache.clear();
  renderClientCache.clear();
}

// Automatically clear per-user cached renders/specs on logout so no data crosses sessions.
try {
  authEvents?.onLogout?.(() => {
    clearMannequinClientCache();
  });
} catch {
  // Ignore when authEvents is mocked or unavailable in isolated unit tests.
}

function fastStringHash(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + (i & 0xff);
    h2 = Math.imul(h2, 0x01000193);
  }
  return `${(h1 >>> 0).toString(16)}_${(h2 >>> 0).toString(16)}_${input.length}`;
}

function lruCacheGet<T>(map: Map<string, CacheEntry<T>>, key: string): T | undefined {
  const entry = map.get(key);
  if (!entry) return undefined;
  if (Date.now() > entry.expiresAt) {
    map.delete(key);
    return undefined;
  }
  map.delete(key);
  map.set(key, entry);
  return entry.value;
}

function lruCacheSet<T>(map: Map<string, CacheEntry<T>>, key: string, value: T, maxSize: number): void {
  if (map.has(key)) {
    map.delete(key);
  } else if (map.size >= maxSize) {
    const oldestKey = map.keys().next().value;
    if (oldestKey !== undefined) {
      map.delete(oldestKey);
    }
  }
  map.set(key, { value, expiresAt: Date.now() + CLIENT_CACHE_TTL_MS });
}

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

export interface DeriveMannequinClientInput {
  photoUri?: string;
  photoBase64?: string;
  photoUrl?: string;
  heightCm?: number;
  gender?: GenderOption;
  weightKg?: number;
  bodyType?: BodyTypeId;
  useVlmRefinement?: boolean;
}

export interface DeriveMannequinClientOptions {
  /** If true (default), return a transparent low-confidence offline fallback when backend is unreachable. */
  allowOfflineFallback?: boolean;
  /** Optional Edge proxy fallback before offline fallback when Express is unreachable. */
  fallbackToEdgeProxy?: boolean;
  /** Optional pre-resolved auth headers (useful in tests). */
  headers?: Record<string, string>;
  /** Skip reading/writing the in-memory client cache. */
  skipCache?: boolean;
}

export interface DeriveMannequinClientResponse extends DeriveMannequinResponse {
  offlineFallback?: boolean;
  transport?: 'express' | 'edge_proxy' | 'offline_fallback';
}

export interface RenderOutfitClientOptions {
  /** If true (default), falls back to Supabase Edge proxy `mannequin-tryon` when Express is unreachable. */
  fallbackToEdgeProxy?: boolean;
  /** Optional pre-resolved auth headers. */
  headers?: Record<string, string>;
  /** Skip reading/writing the in-memory client render cache. */
  skipCache?: boolean;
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

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function isPlaceholderSupabaseUrl(url: string | undefined): boolean {
  if (!url) return true;
  const trimmed = url.trim();
  return !trimmed || trimmed.includes('placeholder.supabase.co');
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
    const data = (err as { response?: { data?: { error?: string; message?: string; code?: string } } }).response?.data;
    if (data && typeof data === 'object') {
      return {
        message: typeof data.error === 'string' ? data.error : typeof data.message === 'string' ? data.message : undefined,
        code: typeof data.code === 'string' ? data.code : undefined,
      };
    }
  }
  if (err instanceof Error) {
    return { message: err.message };
  }
  return {};
}

/**
 * Normalize an uploaded or picked photo on-device before transmitting:
 * max 768x1024, JPEG quality 0.85, base64 encoded.
 */
export async function normalizePhotoForMannequin(photoUri: string): Promise<NormalizePhotoResult> {
  if (!photoUri || typeof photoUri !== 'string') {
    throw new MannequinServiceError('Photo URI is required for normalization', 400, 'invalid_input');
  }

  try {
    let result = await ImageManipulator.manipulateAsync(
      photoUri,
      [{ resize: { width: MANNEQUIN_MAX_PHOTO_WIDTH } }],
      {
        compress: MANNEQUIN_JPEG_QUALITY,
        format: ImageManipulator.SaveFormat.JPEG,
        base64: true,
      },
    );

    if (result.height > MANNEQUIN_MAX_PHOTO_HEIGHT) {
      result = await ImageManipulator.manipulateAsync(
        result.uri || photoUri,
        [{ resize: { height: MANNEQUIN_MAX_PHOTO_HEIGHT } }],
        {
          compress: MANNEQUIN_JPEG_QUALITY,
          format: ImageManipulator.SaveFormat.JPEG,
          base64: true,
        },
      );
    }

    const base64 = result.base64 || '';
    const dataUri = base64
      ? `data:image/jpeg;base64,${base64}`
      : photoUri.startsWith('data:')
        ? photoUri
        : '';

    return {
      uri: result.uri || photoUri,
      base64,
      dataUri,
      width: result.width,
      height: result.height,
    };
  } catch (error) {
    // Resilience: if caller passed a data URI and native manipulator is unavailable, preserve data URI.
    if (photoUri.startsWith('data:image/')) {
      const base64 = photoUri.split(',')[1] || '';
      return {
        uri: photoUri,
        base64,
        dataUri: photoUri,
        width: 0,
        height: 0,
      };
    }
    throw new MannequinServiceError(
      error instanceof Error ? error.message : 'Failed to normalize photo',
      422,
      'normalization_failed',
    );
  }
}

/**
 * Normalize a local/bundled garment image while preserving RGBA alpha transparency (PNG).
 * Used for bundled sample garments or local garment files sent to `/api/tryon/render`.
 */
export async function normalizeGarmentForTryOn(garmentUri: string): Promise<NormalizePhotoResult> {
  if (!garmentUri || typeof garmentUri !== 'string') {
    throw new MannequinServiceError('Garment URI is required for normalization', 400, 'invalid_input');
  }

  try {
    let result = await ImageManipulator.manipulateAsync(
      garmentUri,
      [{ resize: { width: MANNEQUIN_MAX_PHOTO_WIDTH } }],
      {
        compress: 1,
        format: ImageManipulator.SaveFormat.PNG,
        base64: true,
      },
    );

    if (result.height > MANNEQUIN_MAX_PHOTO_HEIGHT) {
      result = await ImageManipulator.manipulateAsync(
        result.uri || garmentUri,
        [{ resize: { height: MANNEQUIN_MAX_PHOTO_HEIGHT } }],
        {
          compress: 1,
          format: ImageManipulator.SaveFormat.PNG,
          base64: true,
        },
      );
    }

    const base64 = result.base64 || '';
    const dataUri = base64
      ? `data:image/png;base64,${base64}`
      : garmentUri.startsWith('data:')
        ? garmentUri
        : '';

    return {
      uri: result.uri || garmentUri,
      base64,
      dataUri,
      width: result.width,
      height: result.height,
    };
  } catch (error) {
    if (garmentUri.startsWith('data:image/')) {
      const base64 = garmentUri.split(',')[1] || '';
      return {
        uri: garmentUri,
        base64,
        dataUri: garmentUri,
        width: 0,
        height: 0,
      };
    }
    throw new MannequinServiceError(
      error instanceof Error ? error.message : 'Failed to normalize garment image',
      422,
      'normalization_failed',
    );
  }
}

/**
 * Compute normalized 768x1024 studio landmarks from body proportions.
 * Matches `buildLandmarksFromProportions` in `backend/api/services/mannequinDeriver.js`.
 */
export function buildLandmarksFromProportions(
  proportions: MannequinProportions,
  canvasW = 768,
  canvasH = 1024,
): MannequinLandmarks {
  const aspectCanvas = canvasW / canvasH;
  const figH = 0.89;
  const yTop = 0.06;
  const cx = 0.5;

  const toHalfX = (widthRatio: number) => clamp((widthRatio * figH) / (2 * aspectCanvas), 0.03, 0.42);

  const headH = proportions.headHeightRatio * figH;
  const torsoH = proportions.torsoLengthRatio * figH;
  const legH = proportions.legLengthRatio * figH;

  const crownY = yTop;
  const chinY = crownY + headH;
  const neckBaseY = chinY + 0.035 * figH;

  const tiltRad = (proportions.shoulderTiltDeg * Math.PI) / 180;
  const shoulderHalfX = toHalfX(proportions.shoulderWidthRatio);
  const shoulderCenterY = neckBaseY + 0.018 * figH;
  const shoulderDy = Math.sin(tiltRad) * shoulderHalfX * aspectCanvas;

  const leftShoulder = { x: round4(cx - shoulderHalfX), y: round4(shoulderCenterY - shoulderDy) };
  const rightShoulder = { x: round4(cx + shoulderHalfX), y: round4(shoulderCenterY + shoulderDy) };

  const chestCenterY = shoulderCenterY + torsoH * 0.30;
  const waistHalfX = toHalfX(proportions.waistWidthRatio);
  const waistY = neckBaseY + torsoH * 0.66;

  const hipHalfX = toHalfX(proportions.hipWidthRatio);
  const hipY = neckBaseY + torsoH * 0.94;
  const pelvisY = clamp(neckBaseY + torsoH, 0.44, 0.62);

  const armSpanX = Math.max(shoulderHalfX + 0.025, hipHalfX + 0.045);
  const elbowY = shoulderCenterY + proportions.armLengthRatio * figH * 0.48;
  const wristY = shoulderCenterY + proportions.armLengthRatio * figH * 0.95;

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

function estimateMeasurementsFromProportions(
  proportions: MannequinProportions,
  heightCm: number,
): MannequinMeasurementsCm {
  const ellipseGirth = (widthCm: number, depthRatio: number) => {
    const a = widthCm / 2;
    const b = (widthCm * depthRatio) / 2;
    return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b)));
  };

  const h = clamp(heightCm, 80, 250);
  return {
    heightCm: round1(h),
    shoulderWidthCm: round1(h * proportions.shoulderWidthRatio),
    chestCm: round1(clamp(ellipseGirth(h * proportions.chestWidthRatio * 0.88, 0.72), 68, 150)),
    waistCm: round1(clamp(ellipseGirth(h * proportions.waistWidthRatio * 0.90, 0.73), 50, 145)),
    hipsCm: round1(clamp(ellipseGirth(h * proportions.hipWidthRatio * 0.92, 0.76), 72, 155)),
    torsoLengthCm: round1(h * proportions.torsoLengthRatio),
    armLengthCm: round1(h * proportions.armLengthRatio),
    inseamCm: round1(h * proportions.legLengthRatio * 0.93),
    thighCm: round1(clamp(ellipseGirth(h * proportions.thighWidthRatio, 0.95), 38, 88)),
  };
}

const BODY_TYPE_RATIO_PRESETS: Record<
  MannequinBodyType,
  { shoulder: number; chest: number; waist: number; hip: number; thigh: number }
> = {
  ectomorph: { shoulder: 0.242, chest: 0.194, waist: 0.152, hip: 0.190, thigh: 0.088 },
  average: { shoulder: 0.262, chest: 0.214, waist: 0.174, hip: 0.212, thigh: 0.100 },
  mesomorph: { shoulder: 0.288, chest: 0.236, waist: 0.180, hip: 0.216, thigh: 0.108 },
  endomorph: { shoulder: 0.278, chest: 0.252, waist: 0.232, hip: 0.256, thigh: 0.124 },
  hourglass: { shoulder: 0.254, chest: 0.220, waist: 0.158, hip: 0.236, thigh: 0.108 },
  pear: { shoulder: 0.238, chest: 0.204, waist: 0.172, hip: 0.246, thigh: 0.118 },
};

export interface OfflineFallbackParams {
  heightCm?: number;
  weightKg?: number;
  bodyType?: BodyTypeId;
  gender?: GenderOption;
  profile?: BodyProfile | null;
  sourcePhotoSha256?: string;
}

/**
 * Deterministic non-CV offline fallback parameterized by active BodyProfile / avatar dimensions.
 * Explicitly tagged `derivationMethod: 'fallback_default'`, `confidence.overall: 'low'`,
 * `score <= 0.35`, and `unknowns: ['offline_client_fallback_no_pixel_cv']` so offline
 * fallback is never misrepresented as pixel-analyzed computer vision.
 */
export function buildOfflineFallbackMannequinSpec(params: OfflineFallbackParams = {}): MannequinSpec {
  const activeProfile = params.profile ?? selectActiveProfile(useBodyProfileStore.getState());
  const legacy = getLegacyAvatarSnapshot();

  const rawGender = params.gender ?? activeProfile?.gender ?? legacy.gender;
  const genderPresentation: MannequinGenderPresentation =
    rawGender === 'male' ? 'male' : rawGender === 'female' ? 'female' : 'neutral';

  const bodyType: MannequinBodyType = params.bodyType ?? activeProfile?.bodyType ?? legacy.bodyType ?? 'average';
  const defaultHeight = genderPresentation === 'female' ? 165 : genderPresentation === 'male' ? 175 : 170;
  const heightCm = clamp(
    Number(params.heightCm ?? activeProfile?.height?.valueCm ?? legacy.heightCm) || defaultHeight,
    80,
    250,
  );
  const weightKg = clamp(
    Number(params.weightKg ?? activeProfile?.weightKg ?? legacy.weightKg) || 70,
    25,
    260,
  );

  const heightM = heightCm / 100;
  const bmi = weightKg / Math.max(0.5, heightM * heightM);
  const bmiDelta = clamp((bmi - 22) * 0.0028, -0.025, 0.045);

  const preset = BODY_TYPE_RATIO_PRESETS[bodyType] ?? BODY_TYPE_RATIO_PRESETS.average;
  const genderShoulderBias = genderPresentation === 'male' ? 0.010 : genderPresentation === 'female' ? -0.010 : 0;
  const genderHipBias = genderPresentation === 'female' ? 0.012 : genderPresentation === 'male' ? -0.006 : 0;

  const shoulderWidthRatio = round4(clamp(preset.shoulder + genderShoulderBias + bmiDelta * 0.45, 0.19, 0.34));
  const chestWidthRatio = round4(clamp(preset.chest + bmiDelta * 0.75, 0.16, 0.32));
  const waistWidthRatio = round4(clamp(preset.waist + bmiDelta * 0.95, 0.12, 0.30));
  const hipWidthRatio = round4(clamp(preset.hip + genderHipBias + bmiDelta * 0.80, 0.16, 0.34));
  const thighWidthRatio = round4(clamp(preset.thigh + bmiDelta * 0.45, 0.06, 0.16));
  const headHeightRatio = 0.135;
  const torsoLengthRatio = 0.31;
  const legLengthRatio = 0.45;
  const armLengthRatio = 0.33;

  const proportions: MannequinProportions = {
    silhouetteAspectRatio: round4(clamp(Math.max(shoulderWidthRatio, hipWidthRatio) * 1.18, 0.20, 0.48)),
    shoulderWidthRatio,
    chestWidthRatio,
    waistWidthRatio,
    hipWidthRatio,
    thighWidthRatio,
    headHeightRatio,
    torsoLengthRatio,
    legLengthRatio,
    armLengthRatio,
    shoulderToHipRatio: round4(shoulderWidthRatio / Math.max(0.01, hipWidthRatio)),
    waistToHipRatio: round4(waistWidthRatio / Math.max(0.01, hipWidthRatio)),
    shoulderTiltDeg: 0,
  };

  const landmarks = buildLandmarksFromProportions(proportions, 768, 1024);
  const estimatedMeasurementsCm = estimateMeasurementsFromProportions(proportions, heightCm);

  return {
    schemaVersion: 'mannequin-spec/v1',
    id: `mq_fallback_${bodyType}_${Math.round(heightCm)}_${Math.round(weightKg)}`,
    sourcePhotoSha256: params.sourcePhotoSha256 || 'offline_fallback_none',
    derivationMethod: 'fallback_default',
    canvasWidth: 768,
    canvasHeight: 1024,
    genderPresentation,
    bodyType,
    pose: {
      type: 'front_standing',
      framing: 'full_body',
      facingAngleDeg: 0,
    },
    proportions,
    landmarks,
    appearance: {
      skinToneHex: '#D8C8B8',
      skinShadowHex: '#B6A391',
      skinHighlightHex: '#EADFD4',
      undertone: 'neutral',
      lightingLuma: 185,
    },
    estimatedMeasurementsCm,
    confidence: {
      overall: 'low',
      score: 0.3,
      perZone: {
        shoulders: 'low',
        torso: 'low',
        waistHips: 'low',
        legs: 'low',
        skinTone: 'low',
      },
    },
    unknowns: ['offline_client_fallback_no_pixel_cv'],
    derivedAt: new Date().toISOString(),
  };
}

/**
 * Derive a MannequinSpec from a user-uploaded photo.
 * Normalizes local photos with `expo-image-manipulator` (`max 768x1024`, JPEG `0.85`, `base64: true`)
 * before calling `POST /api/mannequin/derive` with Supabase JWT auth headers.
 * Falls back transparently to `buildOfflineFallbackMannequinSpec` if the backend is unreachable.
 */
export async function deriveMannequinFromPhoto(
  input: DeriveMannequinClientInput,
  options: DeriveMannequinClientOptions = {},
): Promise<DeriveMannequinClientResponse> {
  const t0 = Date.now();
  const allowOfflineFallback = options.allowOfflineFallback !== false;

  let photoBase64 = input.photoBase64;
  let photoUrl = input.photoUrl;

  if (input.photoUri && !photoBase64) {
    if (/^https?:\/\//i.test(input.photoUri)) {
      photoUrl = photoUrl || input.photoUri;
    } else {
      const normalized = await normalizePhotoForMannequin(input.photoUri);
      photoBase64 = normalized.dataUri || normalized.base64;
    }
  } else if (photoBase64 && photoBase64.startsWith('data:image/')) {
    const normalized = await normalizePhotoForMannequin(photoBase64);
    photoBase64 = normalized.dataUri || photoBase64;
  }

  if (!photoBase64 && !photoUrl) {
    throw new MannequinServiceError('Either photoUri, photoBase64, or photoUrl is required', 400, 'invalid_input');
  }

  const payload: DeriveMannequinRequest = {
    ...(photoBase64 ? { photoBase64 } : {}),
    ...(photoUrl ? { photoUrl } : {}),
    ...(input.heightCm !== undefined ? { heightCm: input.heightCm } : {}),
    ...(input.gender ? { gender: input.gender } : {}),
    ...(input.useVlmRefinement !== undefined ? { useVlmRefinement: input.useVlmRefinement } : {}),
  };

  const headers = options.headers ?? (await getAuthHeaders());
  const authKey = fastStringHash(headers.Authorization || headers.authorization || 'anon');
  const deriveCacheKey = [
    authKey,
    photoBase64 ? `b64:${fastStringHash(photoBase64)}` : `url:${fastStringHash(photoUrl || '')}`,
    input.heightCm ?? '',
    input.gender ?? '',
    input.useVlmRefinement ?? '',
  ].join('|');

  if (!options.skipCache) {
    const cached = lruCacheGet(deriveClientCache, deriveCacheKey);
    if (cached) {
      return {
        ...cached,
        cached: true,
        elapsedMs: 0,
      };
    }
  }

  const expressBase = normalizeBaseUrl(Config.api?.url);
  const supabaseBase = normalizeBaseUrl(Config.supabase?.url);

  let lastStatus: number | undefined;
  let lastMessage: string | undefined;
  let lastCode: string | undefined;

  if (expressBase) {
    try {
      const res = await axios.post<DeriveMannequinResponse>(
        `${expressBase}/api/mannequin/derive`,
        payload,
        { headers, timeout: DERIVE_TIMEOUT_MS },
      );

      if (res?.data?.mannequinSpec) {
        const result: DeriveMannequinClientResponse = {
          ...res.data,
          offlineFallback: false,
          transport: 'express',
        };
        if (!options.skipCache && result.mannequinSpec.derivationMethod !== 'fallback_default') {
          lruCacheSet(deriveClientCache, deriveCacheKey, result, DERIVE_CACHE_MAX);
        }
        return result;
      }
      throw new MannequinServiceError('Invalid response from mannequin derivation API', 502, 'invalid_response');
    } catch (err) {
      if (err instanceof MannequinServiceError && err.code === 'invalid_response') {
        lastStatus = err.status;
        lastMessage = err.message;
        lastCode = err.code;
      } else {
        const status = extractHttpStatus(err);
        const { message, code } = extractErrorPayload(err);
        lastStatus = status;
        lastMessage = isTimeoutError(err)
          ? 'Mannequin derivation timed out. Please try again.'
          : message;
        lastCode = isTimeoutError(err) ? 'timeout' : code;

        // Never swallow explicit client/auth/validation rejections (400/401/403/422)
        if (status && status >= 400 && status < 500 && status !== 404 && status !== 408 && status !== 429) {
          throw new MannequinServiceError(message || 'Photo could not be processed for mannequin derivation', status, code);
        }
      }
    }
  }

  // Optional Supabase Edge proxy attempt if explicitly requested and configured
  if (options.fallbackToEdgeProxy && !isPlaceholderSupabaseUrl(supabaseBase)) {
    try {
      const edgeRes = await axios.post<DeriveMannequinResponse>(
        `${supabaseBase}/functions/v1/mannequin-tryon`,
        { action: 'derive', ...payload },
        { headers: buildEdgeHeaders(headers), timeout: DERIVE_TIMEOUT_MS },
      );
      if (edgeRes?.data?.mannequinSpec) {
        const result: DeriveMannequinClientResponse = {
          ...edgeRes.data,
          offlineFallback: false,
          transport: 'edge_proxy',
        };
        if (!options.skipCache && result.mannequinSpec.derivationMethod !== 'fallback_default') {
          lruCacheSet(deriveClientCache, deriveCacheKey, result, DERIVE_CACHE_MAX);
        }
        return result;
      }
    } catch (edgeErr) {
      const edgeStatus = extractHttpStatus(edgeErr);
      const edgeInfo = extractErrorPayload(edgeErr);
      if (edgeStatus && edgeStatus >= 400 && edgeStatus < 500 && edgeStatus !== 404) {
        throw new MannequinServiceError(
          edgeInfo.message || 'Photo could not be processed by mannequin edge proxy',
          edgeStatus,
          edgeInfo.code,
        );
      }
      if (isTimeoutError(edgeErr)) {
        lastStatus = 504;
        lastCode = 'timeout';
        lastMessage = 'Mannequin derivation timed out. Please try again.';
      }
    }
  }

  if (!allowOfflineFallback) {
    throw new MannequinServiceError(
      lastMessage || 'Mannequin derivation backend is unreachable',
      lastStatus || 503,
      lastCode || 'backend_unreachable',
    );
  }

  const fallbackSpec = buildOfflineFallbackMannequinSpec({
    heightCm: input.heightCm,
    weightKg: input.weightKg,
    bodyType: input.bodyType,
    gender: input.gender,
  });

  return {
    success: true,
    mannequinSpec: fallbackSpec,
    cached: false,
    elapsedMs: Date.now() - t0,
    offlineFallback: true,
    transport: 'offline_fallback',
  };
}

/**
 * Render a multi-garment outfit on a derived MannequinSpec via `POST /api/tryon/render`,
 * falling back to the Supabase Edge proxy `mannequin-tryon` when Express is unreachable
 * and Supabase Edge Functions are configured.
 */
export async function renderMultiGarmentOutfit(
  request: MultiGarmentTryOnRequest,
  options: RenderOutfitClientOptions = {},
): Promise<MultiGarmentTryOnResult> {
  if (!request?.mannequinSpec || request.mannequinSpec.schemaVersion !== 'mannequin-spec/v1') {
    throw new MannequinServiceError('Valid mannequinSpec (mannequin-spec/v1) is required', 400, 'invalid_spec');
  }
  if (!Array.isArray(request.garments) || request.garments.length === 0) {
    throw new MannequinServiceError('At least one garment is required to render', 400, 'invalid_garments');
  }

  const headers = options.headers ?? (await getAuthHeaders());
  const fallbackToEdgeProxy = options.fallbackToEdgeProxy !== false;
  const authKey = fastStringHash(headers.Authorization || headers.authorization || 'anon');
  const garmentsKey = request.garments
    .map((g) =>
      [
        g.slot,
        g.id,
        fastStringHash(g.imageUri || ''),
        g.fitIntent || 'regular',
        g.tuckPolicy || 'auto',
        g.sizeLabel || '',
      ].join(':'),
    )
    .join(',');
  const renderCacheKey = [
    authKey,
    request.mannequinSpec.id,
    request.mannequinSpec.sourcePhotoSha256,
    request.mannequinSpec.derivedAt,
    request.outputWidth ?? 768,
    request.outputHeight ?? 1024,
    request.includePlacements !== false ? '1' : '0',
    garmentsKey,
  ].join('|');

  if (!options.skipCache) {
    const cached = lruCacheGet(renderClientCache, renderCacheKey);
    if (cached) {
      return {
        ...cached,
        diagnostics: {
          ...cached.diagnostics,
          cacheHits: {
            mannequin: true,
            garments: request.garments.length,
          },
          timingsMs: {
            ...cached.diagnostics.timingsMs,
            total: 0,
          },
        },
      };
    }
  }

  const expressBase = normalizeBaseUrl(Config.api?.url);
  const supabaseBase = normalizeBaseUrl(Config.supabase?.url);

  let lastStatus: number | undefined;
  let lastMessage: string | undefined;
  let lastCode: string | undefined;

  if (expressBase) {
    try {
      const res = await axios.post<MultiGarmentTryOnResult>(
        `${expressBase}/api/tryon/render`,
        request,
        { headers, timeout: RENDER_TIMEOUT_MS },
      );
      if (res?.data?.success && res.data.resultImage) {
        if (!options.skipCache) {
          lruCacheSet(renderClientCache, renderCacheKey, res.data, RENDER_CACHE_MAX);
        }
        return res.data;
      }
      throw new MannequinServiceError('Invalid response from try-on render API', 502, 'invalid_response');
    } catch (err) {
      if (err instanceof MannequinServiceError && err.code === 'invalid_response') {
        lastStatus = err.status;
        lastMessage = err.message;
        lastCode = err.code;
      } else {
        const status = extractHttpStatus(err);
        const { message, code } = extractErrorPayload(err);
        lastStatus = status;
        lastMessage = isTimeoutError(err)
          ? 'HD outfit rendering timed out. Live mannequin preview remains active.'
          : message;
        lastCode = isTimeoutError(err) ? 'timeout' : code;

        // Do not bypass auth/entitlement/validation/rate-limit failures (400/401/403/422/429)
        if (status && status >= 400 && status < 500 && status !== 404 && status !== 408 && status !== 410) {
          throw new MannequinServiceError(message || 'Try-on render rejected', status, code);
        }
      }
    }
  }

  if (fallbackToEdgeProxy && !isPlaceholderSupabaseUrl(supabaseBase)) {
    try {
      const edgeRes = await axios.post<MultiGarmentTryOnResult>(
        `${supabaseBase}/functions/v1/mannequin-tryon`,
        { action: 'render', ...request },
        { headers: buildEdgeHeaders(headers), timeout: RENDER_TIMEOUT_MS },
      );
      if (edgeRes?.data?.success && edgeRes.data.resultImage) {
        if (!options.skipCache) {
          lruCacheSet(renderClientCache, renderCacheKey, edgeRes.data, RENDER_CACHE_MAX);
        }
        return edgeRes.data;
      }
      throw new MannequinServiceError('Invalid response from try-on edge proxy', 502, 'invalid_response');
    } catch (edgeErr) {
      if (edgeErr instanceof MannequinServiceError) {
        throw edgeErr;
      }
      const edgeStatus = extractHttpStatus(edgeErr);
      const edgeInfo = extractErrorPayload(edgeErr);
      const timedOut = isTimeoutError(edgeErr);
      throw new MannequinServiceError(
        timedOut
          ? 'HD outfit rendering timed out. Live mannequin preview remains active.'
          : edgeInfo.message || 'Multi-garment try-on render is unavailable',
        edgeStatus || (timedOut ? 504 : lastStatus || 502),
        timedOut ? 'timeout' : edgeInfo.code || lastCode || 'render_failed',
      );
    }
  }

  throw new MannequinServiceError(
    lastMessage || 'Unable to render multi-garment try-on',
    lastStatus || 503,
    lastCode || 'render_unavailable',
  );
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
export function mapCategoryToTryOnSlot(category?: string, subCategory?: string, name?: string): TryOnGarmentSlot {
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
  items: ReadonlyArray<Pick<ClothingItem, 'id' | 'name' | 'category' | 'subCategory' | 'imageUrl' | 'thumbnailUrl'> & { fitIntent?: GarmentFitIntent }>,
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
