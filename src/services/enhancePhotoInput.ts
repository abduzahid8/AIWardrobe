import { Image as MediaImage } from '../components/MediaImage';
import * as FileSystem from 'expo-file-system/legacy';
import * as ImageManipulator from 'expo-image-manipulator';
import { decode as decodeBase64, encode as encodeBase64 } from 'base64-arraybuffer';
import { supabase } from '../../lib/supabase';
import useAuthStore from '../../store/auth';
import useWardrobeStore from '../../store/wardrobeStore';
import { authEvents } from '../../store/authEvents';
import { wardrobeMediaReference, wardrobeMediaHeaders } from './wardrobeMedia';
import { resolvePendingWardrobeImage } from './pendingWardrobeMedia';

export const ENHANCE_MAX_RAW_BYTES = 7_000_000;
export const ENHANCE_MAX_PIXELS = 24_000_000;
export const ENHANCE_HARD_MAX_BYTES = 10 * 1024 * 1024;
export const ENHANCE_NORMALIZE_JPEG_COMPRESS = 0.96;
const UNKNOWN_DIMS_FALLBACK_MAX_WIDTH = 4000;

export interface RemoteFetchConfig {
  downloadUrl: string;
  headers?: Record<string, string>;
}

export type ResolveEnhanceMediaUrlFn = (uri: string) => Promise<RemoteFetchConfig>;

export type GetImageSizeFn = (
  uri: string,
  success?: (width: number, height: number) => void,
  failure?: (error: unknown) => void,
) => unknown;

export interface PrepareEnhancePhotoOptions {
  cachePrefix?: string;
  resolveUrlFn?: ResolveEnhanceMediaUrlFn;
  getSizeFn?: GetImageSizeFn;
}

type LegacyGetInfoWithSize = (
  fileUri: string,
  options?: { size?: boolean; md5?: boolean },
) => Promise<FileSystem.FileInfo>;

function normalizeCacheRoot(cacheDir: string): string {
  return cacheDir.endsWith('/') ? cacheDir : `${cacheDir}/`;
}

function stripDataPrefix(value: string): string {
  const trimmed = value.trim();
  if (!/^data:/i.test(trimmed)) return trimmed;
  const commaIdx = trimmed.indexOf(',');
  return commaIdx !== -1 ? trimmed.slice(commaIdx + 1).trim() : trimmed;
}

export function estimateBase64DecodedBytes(rawBase64: string): number {
  const clean = rawBase64.replace(/\s+/g, '');
  if (!clean) return 0;
  const padding = clean.endsWith('==') ? 2 : clean.endsWith('=') ? 1 : 0;
  return Math.max(0, Math.floor((clean.length * 3) / 4) - padding);
}

function hasUnsupportedMagicHeader(rawBase64: string): boolean {
  const clean = stripDataPrefix(rawBase64).replace(/\s+/g, '');
  if (clean.length < 16) return false;
  const sample = clean.slice(0, 48);
  if (sample.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(sample)) {
    return false;
  }
  try {
    const bytes = new Uint8Array(decodeBase64(sample));
    const ascii = (start: number, end: number) =>
      bytes.length >= end ? String.fromCharCode(...bytes.slice(start, end)) : '';

    // WebP: RIFF....WEBP
    if (bytes.length >= 12 && ascii(0, 4) === 'RIFF' && ascii(8, 12) === 'WEBP') return true;
    // ISO-BMFF (HEIC / HEIF / AVIF): ....ftyp
    if (bytes.length >= 12 && ascii(4, 8) === 'ftyp') return true;
    // GIF
    if (bytes.length >= 6 && (ascii(0, 6) === 'GIF87a' || ascii(0, 6) === 'GIF89a')) return true;
    // BMP
    if (bytes.length >= 2 && bytes[0] === 0x42 && bytes[1] === 0x4d) return true;
    // TIFF
    if (
      bytes.length >= 4 &&
      ((bytes[0] === 0x49 && bytes[1] === 0x49 && bytes[2] === 0x2a && bytes[3] === 0x00) ||
        (bytes[0] === 0x4d && bytes[1] === 0x4d && bytes[2] === 0x00 && bytes[3] === 0x2a))
    ) {
      return true;
    }
    // Interlaced PNG (ai-process rejects interlaced PNG inputs at byte 28)
    if (
      bytes.length >= 29 &&
      bytes[0] === 0x89 &&
      bytes[1] === 0x50 &&
      bytes[2] === 0x4e &&
      bytes[3] === 0x47 &&
      bytes[28] !== 0
    ) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

function isDirectSupportedUriFormat(uri: string): boolean {
  if (/^(ph|assets-library|content):\/\//i.test(uri)) return false;
  const cleanPath = uri.split(/[?#]/)[0];
  const extMatch = cleanPath.match(/\.([a-z0-9]+)$/i);
  if (!extMatch) return true;
  const ext = extMatch[1].toLowerCase();
  return ext === 'jpg' || ext === 'jpeg' || ext === 'png';
}

async function probeFileSizeBytes(localUri: string): Promise<number | null> {
  const getInfo = (FileSystem as unknown as { getInfoAsync?: LegacyGetInfoWithSize }).getInfoAsync;
  if (typeof getInfo !== 'function') return null;
  try {
    const info = await getInfo(localUri, { size: true });
    if (info && info.exists && typeof (info as { size?: unknown }).size === 'number') {
      const size = (info as { size: number }).size;
      return Number.isFinite(size) && size >= 0 ? size : null;
    }
    return null;
  } catch {
    return null;
  }
}

async function probeImageDimensions(
  localUri: string,
  customGetSize?: GetImageSizeFn,
): Promise<{ width: number; height: number } | null> {
  let fn: GetImageSizeFn | undefined = customGetSize;
  if (!fn) {
    const mediaGetSize = MediaImage?.getSize as unknown as
      | (GetImageSizeFn & { _isMockFunction?: boolean })
      | undefined;
    // jest-expo's built-in ImageViewManager.getSize mock crashes on nextTick when
    // RN 0.86's 1-arg Promise Image.getSize calls it without a callback. Only use
    // MediaImage.getSize automatically outside Jest or when explicitly mocked.
    if (
      typeof mediaGetSize === 'function' &&
      (!process.env.JEST_WORKER_ID || Boolean(mediaGetSize._isMockFunction))
    ) {
      fn = mediaGetSize;
    }
  }
  if (typeof fn !== 'function') return null;

  const mockFn = fn as unknown as {
    _isMockFunction?: boolean;
    getMockImplementation?: () => unknown;
  };
  if (mockFn._isMockFunction && typeof mockFn.getMockImplementation === 'function' && !mockFn.getMockImplementation()) {
    return null;
  }

  return new Promise((resolve) => {
    let settled = false;
    let guardTimer: ReturnType<typeof setTimeout> | undefined;

    const finish = (dims: { width: number; height: number } | null) => {
      if (settled) return;
      settled = true;
      if (guardTimer !== undefined) clearTimeout(guardTimer);
      resolve(dims);
    };

    guardTimer = setTimeout(() => finish(null), 50);
    if (typeof (guardTimer as unknown as { unref?: () => void })?.unref === 'function') {
      (guardTimer as unknown as { unref: () => void }).unref();
    }

    try {
      const maybePromise = fn(
        localUri,
        (width: number, height: number) => {
          if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) {
            finish({ width, height });
          } else {
            finish(null);
          }
        },
        () => finish(null),
      );

      if (maybePromise && typeof (maybePromise as Promise<unknown>).then === 'function') {
        (maybePromise as Promise<unknown>).then(
          (res) => {
            if (
              res &&
              typeof res === 'object' &&
              Number.isFinite((res as { width?: number }).width) &&
              Number.isFinite((res as { height?: number }).height) &&
              (res as { width: number }).width > 0 &&
              (res as { height: number }).height > 0
            ) {
              finish({
                width: (res as { width: number }).width,
                height: (res as { height: number }).height,
              });
            } else if (
              Array.isArray(res) &&
              Number.isFinite(res[0]) &&
              Number.isFinite(res[1]) &&
              res[0] > 0 &&
              res[1] > 0
            ) {
              finish({ width: res[0], height: res[1] });
            } else {
              finish(null);
            }
          },
          () => finish(null),
        );
      }
    } catch {
      finish(null);
    }
  });
}

function computePixelBoundResize(
  width: number,
  height: number,
  maxPixels: number,
): { width: number } | { height: number } | null {
  if (width * height <= maxPixels) return null;
  const scale = Math.sqrt(maxPixels / (width * height));
  if (width >= height) {
    let targetWidth = Math.max(1, Math.floor(width * scale));
    while (targetWidth > 1 && targetWidth * Math.round((height * targetWidth) / width) > maxPixels) {
      targetWidth -= 1;
    }
    return { width: targetWidth };
  }
  let targetHeight = Math.max(1, Math.floor(height * scale));
  while (targetHeight > 1 && Math.round((width * targetHeight) / height) * targetHeight > maxPixels) {
    targetHeight -= 1;
  }
  return { height: targetHeight };
}

async function normalizeViaImageManipulator(
  sourceUri: string,
  dims: { width: number; height: number } | null,
  fileSize: number | null,
): Promise<string> {
  if (typeof ImageManipulator?.manipulateAsync !== 'function') {
    throw new Error('Image normalization unavailable');
  }

  const tempFiles: string[] = [];
  const trackTemp = (candidateUri?: string) => {
    if (candidateUri && candidateUri !== sourceUri && !tempFiles.includes(candidateUri)) {
      tempFiles.push(candidateUri);
    }
  };

  try {
    const initialResize = dims
      ? computePixelBoundResize(dims.width, dims.height, ENHANCE_MAX_PIXELS)
      : fileSize !== null && fileSize > ENHANCE_MAX_RAW_BYTES
        ? { width: UNKNOWN_DIMS_FALLBACK_MAX_WIDTH }
        : null;

    const actions: ImageManipulator.Action[] = initialResize ? [{ resize: initialResize }] : [];
    let manipulated = await ImageManipulator.manipulateAsync(sourceUri, actions, {
      compress: ENHANCE_NORMALIZE_JPEG_COMPRESS,
      format: ImageManipulator.SaveFormat.JPEG,
      base64: true,
    });
    trackTemp(manipulated?.uri);

    let normalizedBase64 =
      manipulated?.base64 ||
      (manipulated?.uri
        ? await FileSystem.readAsStringAsync(manipulated.uri, { encoding: 'base64' })
        : '');
    if (!normalizedBase64) throw new Error('Empty normalized image data');

    let decodedBytes = estimateBase64DecodedBytes(stripDataPrefix(normalizedBase64));
    let curWidth = manipulated?.width || dims?.width || UNKNOWN_DIMS_FALLBACK_MAX_WIDTH;
    let curHeight = manipulated?.height || dims?.height || UNKNOWN_DIMS_FALLBACK_MAX_WIDTH;
    let curPixels =
      manipulated?.width && manipulated?.height ? manipulated.width * manipulated.height : 0;

    for (
      let pass = 0;
      pass < 2 && (decodedBytes > ENHANCE_MAX_RAW_BYTES || curPixels > ENHANCE_MAX_PIXELS);
      pass++
    ) {
      const byteScale =
        decodedBytes > ENHANCE_MAX_RAW_BYTES
          ? Math.min(0.85, Math.sqrt(ENHANCE_MAX_RAW_BYTES / decodedBytes) * 0.94)
          : 1;
      const pixelScale =
        curPixels > ENHANCE_MAX_PIXELS ? Math.sqrt(ENHANCE_MAX_PIXELS / curPixels) * 0.98 : 1;
      const stepScale = Math.min(byteScale, pixelScale, 0.85);
      const stepResize =
        curWidth >= curHeight
          ? { width: Math.max(512, Math.floor(curWidth * stepScale)) }
          : { height: Math.max(512, Math.floor(curHeight * stepScale)) };

      manipulated = await ImageManipulator.manipulateAsync(
        sourceUri,
        [{ resize: stepResize }],
        {
          compress: pass === 0 ? 0.92 : 0.88,
          format: ImageManipulator.SaveFormat.JPEG,
          base64: true,
        },
      );
      trackTemp(manipulated?.uri);

      normalizedBase64 =
        manipulated?.base64 ||
        (manipulated?.uri
          ? await FileSystem.readAsStringAsync(manipulated.uri, { encoding: 'base64' })
          : '');
      if (!normalizedBase64) throw new Error('Empty normalized image data');

      decodedBytes = estimateBase64DecodedBytes(stripDataPrefix(normalizedBase64));
      curWidth = manipulated?.width || Math.max(512, Math.floor(curWidth * stepScale));
      curHeight = manipulated?.height || Math.max(512, Math.floor(curHeight * stepScale));
      curPixels =
        manipulated?.width && manipulated?.height ? manipulated.width * manipulated.height : 0;
    }

    if (decodedBytes > ENHANCE_HARD_MAX_BYTES) {
      throw new Error('Image exceeds maximum supported size');
    }

    return stripDataPrefix(normalizedBase64);
  } finally {
    if (typeof FileSystem.deleteAsync === 'function') {
      for (const tempUri of tempFiles) {
        await FileSystem.deleteAsync(tempUri, { idempotent: true }).catch(() => undefined);
      }
    }
  }
}

async function readOrNormalizeLocalFile(
  localUri: string,
  getSizeFn?: GetImageSizeFn,
): Promise<string> {
  const directFormat = isDirectSupportedUriFormat(localUri);
  const [fileSize, dims] = await Promise.all([
    probeFileSizeBytes(localUri),
    probeImageDimensions(localUri, getSizeFn),
  ]);
  const totalPixels = dims ? dims.width * dims.height : null;

  const withinByteLimit = fileSize === null || fileSize <= ENHANCE_MAX_RAW_BYTES;
  const withinPixelLimit = totalPixels === null || totalPixels <= ENHANCE_MAX_PIXELS;

  if (directFormat && withinByteLimit && withinPixelLimit) {
    const rawBase64 = await FileSystem.readAsStringAsync(localUri, { encoding: 'base64' });
    if (!rawBase64) throw new Error('Empty image data');
    const cleanBase64 = stripDataPrefix(rawBase64);
    const estimatedBytes = estimateBase64DecodedBytes(cleanBase64);
    if (estimatedBytes <= ENHANCE_MAX_RAW_BYTES && !hasUnsupportedMagicHeader(cleanBase64)) {
      return rawBase64;
    }
    if (typeof ImageManipulator?.manipulateAsync === 'function') {
      return normalizeViaImageManipulator(localUri, dims, Math.max(fileSize ?? 0, estimatedBytes));
    }
    if (estimatedBytes > ENHANCE_HARD_MAX_BYTES) {
      throw new Error('Image exceeds maximum supported size');
    }
    return rawBase64;
  }

  return normalizeViaImageManipulator(localUri, dims, fileSize);
}

export async function resolveRemoteFetchConfig(uri: string): Promise<RemoteFetchConfig> {
  const ref = wardrobeMediaReference(uri);
  if (!ref) return { downloadUrl: uri, headers: undefined };
  let session = useAuthStore.getState().session;
  if (!session?.access_token) {
    const { data } = await supabase.auth.getSession();
    session = data.session;
  }
  const owner = session?.user?.id;
  const token = session?.access_token;
  if (!owner || !token || ref.owner !== owner || !authEvents.canApplyToUser(owner)) {
    throw new Error('Signed-in account required');
  }
  return {
    downloadUrl: ref.canonicalUrl,
    headers: wardrobeMediaHeaders(ref.canonicalUrl, owner, token),
  };
}

export async function downloadEnhanceSourceToCache(
  uri: string,
  prefix = 'enhance-src',
  resolveUrlFn: ResolveEnhanceMediaUrlFn = resolveRemoteFetchConfig,
): Promise<{ localUri: string; cleanup: () => Promise<void> }> {
  if (!FileSystem.cacheDirectory || typeof FileSystem.downloadAsync !== 'function') {
    throw new Error('Cache download unavailable');
  }
  const { downloadUrl, headers } = await resolveUrlFn(uri);
  const extMatch = downloadUrl.split(/[?#]/)[0].match(/\.(jpg|jpeg|png|webp|heic|heif)$/i);
  const ext = extMatch ? extMatch[1].toLowerCase() : 'jpg';
  const cacheRoot = normalizeCacheRoot(FileSystem.cacheDirectory);
  const tempFile = `${cacheRoot}${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.${ext}`;
  const downloaded = await FileSystem.downloadAsync(
    downloadUrl,
    tempFile,
    headers ? { headers } : undefined,
  );
  if (downloaded.status && downloaded.status >= 400) {
    if (typeof FileSystem.deleteAsync === 'function') {
      await FileSystem.deleteAsync(tempFile, { idempotent: true }).catch(() => undefined);
    }
    throw new Error(`Image download failed (${downloaded.status})`);
  }
  return {
    localUri: downloaded.uri || tempFile,
    cleanup: async () => {
      if (typeof FileSystem.deleteAsync === 'function') {
        await FileSystem.deleteAsync(tempFile, { idempotent: true }).catch(() => undefined);
      }
    },
  };
}

/**
 * Prepares an image payload for ExternalAIService.enhancePhoto:
 * - Zero recompression when already JPEG/PNG, <= 7MB binary, and <= 24MP.
 * - Automatically converts HEIC/HEIF/WebP/other formats or downscales >7MB / >24MP
 *   images on a temporary cache copy via ImageManipulator (JPEG 0.96), never
 *   mutating the caller's original URI and cleaning up all temp files in finally.
 */
export async function prepareEnhancePhotoPayload(
  uri: string,
  resolveUrlOrOptions?: ResolveEnhanceMediaUrlFn | PrepareEnhancePhotoOptions,
): Promise<string> {
  if (!uri || !uri.trim()) throw new Error('Missing image URI');
  const trimmedUri = uri.trim();

  const options: PrepareEnhancePhotoOptions =
    typeof resolveUrlOrOptions === 'function'
      ? { resolveUrlFn: resolveUrlOrOptions }
      : resolveUrlOrOptions ?? {};
  const cachePrefix = options.cachePrefix || 'enhance-src';
  const resolveUrlFn = options.resolveUrlFn ?? resolveRemoteFetchConfig;

  if (/^data:/i.test(trimmedUri)) {
    const match = trimmedUri.match(/^data:([^;,]+)?(?:;[^,]*)?,([\s\S]+)$/i);
    if (!match) return trimmedUri;
    const mime = (match[1] || 'image/jpeg').trim().toLowerCase();
    const rawBody = match[2].trim();
    const estimatedBytes = estimateBase64DecodedBytes(rawBody);
    const supportedDataMime = mime === 'image/jpeg' || mime === 'image/jpg' || mime === 'image/png';
    if (
      supportedDataMime &&
      estimatedBytes <= ENHANCE_MAX_RAW_BYTES &&
      !hasUnsupportedMagicHeader(rawBody)
    ) {
      return trimmedUri;
    }

    if (
      FileSystem.cacheDirectory &&
      typeof FileSystem.writeAsStringAsync === 'function' &&
      typeof ImageManipulator?.manipulateAsync === 'function'
    ) {
      const ext =
        mime.includes('png')
          ? 'png'
          : mime.includes('webp')
            ? 'webp'
            : mime.includes('heic')
              ? 'heic'
              : mime.includes('heif')
                ? 'heif'
                : 'jpg';
      const cacheRoot = normalizeCacheRoot(FileSystem.cacheDirectory);
      const tempDataFile = `${cacheRoot}${cachePrefix}-data-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.${ext}`;
      try {
        await FileSystem.writeAsStringAsync(tempDataFile, rawBody, { encoding: 'base64' });
        return await normalizeViaImageManipulator(tempDataFile, null, estimatedBytes);
      } finally {
        if (typeof FileSystem.deleteAsync === 'function') {
          await FileSystem.deleteAsync(tempDataFile, { idempotent: true }).catch(() => undefined);
        }
      }
    }

    return trimmedUri;
  }

  if (/^https?:\/\//i.test(trimmedUri)) {
    if (FileSystem.cacheDirectory && typeof FileSystem.downloadAsync === 'function') {
      const { localUri, cleanup } = await downloadEnhanceSourceToCache(
        trimmedUri,
        cachePrefix,
        resolveUrlFn,
      );
      try {
        return await readOrNormalizeLocalFile(localUri, options.getSizeFn);
      } finally {
        await cleanup();
      }
    }
    const { downloadUrl, headers } = await resolveUrlFn(trimmedUri);
    const response = await fetch(downloadUrl, headers ? { headers } : undefined);
    if (!response.ok) throw new Error(`Image fetch failed (${response.status})`);
    return encodeBase64(await response.arrayBuffer());
  }

  const owner = typeof authEvents?.getUserId === 'function' ? authEvents.getUserId() : null;
  const resolved =
    owner && typeof resolvePendingWardrobeImage === 'function'
      ? resolvePendingWardrobeImage(trimmedUri, owner) || trimmedUri
      : trimmedUri;
  return readOrNormalizeLocalFile(resolved, options.getSizeFn);
}

export async function persistEnhancedPhotoPreview(
  dataUrl: string,
  mimeType?: 'image/jpeg' | 'image/png',
  cachePrefix = 'enhanced',
): Promise<{ uri: string; isTempCacheFile: boolean }> {
  const match = dataUrl.match(/^data:(image\/[a-z0-9.+-]+);base64,([\s\S]+)$/i);
  const resolvedMime = (match?.[1] || mimeType || 'image/jpeg').toLowerCase();
  const ext = resolvedMime === 'image/png' ? 'png' : 'jpg';
  const base64Body = (match ? match[2] : dataUrl).trim();
  const canonicalDataUrl = dataUrl.startsWith('data:')
    ? dataUrl
    : `data:${resolvedMime};base64,${base64Body}`;
  if (
    FileSystem.cacheDirectory &&
    typeof FileSystem.writeAsStringAsync === 'function' &&
    base64Body
  ) {
    const cacheRoot = normalizeCacheRoot(FileSystem.cacheDirectory);
    const fileUri = `${cacheRoot}${cachePrefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.${ext}`;
    try {
      await FileSystem.writeAsStringAsync(fileUri, base64Body, { encoding: 'base64' });
      return { uri: fileUri, isTempCacheFile: true };
    } catch {
      // Fall back to returning the data URL directly.
    }
  }
  return { uri: canonicalDataUrl, isTempCacheFile: false };
}

export function hasPendingItemCreate(itemId: string): boolean {
  if (!itemId) return false;
  const getState = (
    useWardrobeStore as unknown as {
      getState?: () => {
        pendingActions?: Array<{ type?: string; payload?: Record<string, unknown> }>;
      };
    }
  )?.getState;
  if (typeof getState !== 'function') return false;
  const state = getState();
  return (
    Array.isArray(state?.pendingActions) &&
    state.pendingActions.some(
      (action) => action?.type === 'add_item' && action?.payload?.id === itemId,
    )
  );
}

/**
 * Ensures an offline-queued `add_item` for `itemId` is flushed via `syncToServer()`
 * before issuing direct remote row updates (`saveClothingEdits` / `saveClothingMediaUpdate`).
 */
export async function flushPendingItemCreateBeforeSave(itemId: string): Promise<void> {
  if (!hasPendingItemCreate(itemId)) return;
  const getState = (
    useWardrobeStore as unknown as {
      getState?: () => {
        syncToServer?: () => Promise<void>;
      };
    }
  )?.getState;
  const state = typeof getState === 'function' ? getState() : undefined;
  if (typeof state?.syncToServer === 'function') {
    await state.syncToServer();
  }
}
