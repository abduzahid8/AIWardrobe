import { Platform } from 'react-native';
import { createVideoPlayer, type VideoPlayer, type VideoThumbnail } from 'expo-video';
import * as FileSystem from 'expo-file-system/legacy';

export interface VideoFrameSample {
  timeMs: number;
  base64: string;
}

export interface WardrobeVideoSampleOptions {
  targetIntervalMs?: number;
  minFrames?: number;
  maxFrames?: number;
}

export interface ReadWardrobeVideoFramesOptions extends WardrobeVideoSampleOptions {
  maxDimension?: number;
  fallbackDurationMs?: number;
  onFrameProgress?: (done: number, total: number) => void;
}

const MAX_WARDROBE_SAMPLE_FRAMES = 36;
const DEFAULT_WARDROBE_MIN_FRAMES = 4;
const DEFAULT_WARDROBE_MAX_FRAMES = 24;
const DEFAULT_WARDROBE_INTERVAL_MS = 1000;
const DEFAULT_WARDROBE_MAX_DIMENSION = 1024;
const DEFAULT_METADATA_TIMEOUT_MS = 10_000;
const WARDROBE_METADATA_TIMEOUT_MS = 20_000;

function createAbortError(): Error {
  return Object.assign(new Error('Video analysis cancelled'), { name: 'AbortError' });
}

function validateDurationSeconds(durationSeconds: number): number {
  if (!Number.isFinite(durationSeconds) || durationSeconds <= 0) {
    throw new Error('Video duration unavailable');
  }
  const durationMs = durationSeconds * 1000;
  if (!Number.isSafeInteger(Math.ceil(durationMs))) {
    throw new Error('Invalid video duration');
  }
  return durationMs;
}

/** Sample the beginning, middle and end without requesting the end-of-file boundary. */
export function videoSampleTimes(durationSeconds: number): number[] {
  const durationMs = validateDurationSeconds(durationSeconds);
  return [...new Set([0.1, 0.5, 0.9].map(fraction => Math.floor(durationMs * fraction)))];
}

/** Sample across the full closet video timeline (4% to 96%, bounded to <= 36 frames). */
export function wardrobeVideoSampleTimes(
  durationSeconds: number,
  options?: WardrobeVideoSampleOptions
): number[] {
  const durationMs = validateDurationSeconds(durationSeconds);
  const targetIntervalMs =
    Number.isFinite(options?.targetIntervalMs) && (options?.targetIntervalMs ?? 0) > 0
      ? options!.targetIntervalMs!
      : DEFAULT_WARDROBE_INTERVAL_MS;

  const rawMax = options?.maxFrames ?? DEFAULT_WARDROBE_MAX_FRAMES;
  const maxFrames = Math.min(
    MAX_WARDROBE_SAMPLE_FRAMES,
    Math.max(1, Number.isFinite(rawMax) ? Math.floor(rawMax) : DEFAULT_WARDROBE_MAX_FRAMES)
  );
  const rawMin = options?.minFrames ?? DEFAULT_WARDROBE_MIN_FRAMES;
  const minFrames = Math.min(
    maxFrames,
    Math.max(1, Number.isFinite(rawMin) ? Math.floor(rawMin) : DEFAULT_WARDROBE_MIN_FRAMES)
  );

  const startMs = Math.floor(durationMs * 0.04);
  const endMs = Math.floor(durationMs * 0.96);
  const spanMs = Math.max(0, endMs - startMs);
  const targetCount = Math.round(spanMs / targetIntervalMs) + 1;
  const count = Math.min(maxFrames, Math.max(minFrames, targetCount));

  if (count === 1) {
    return [Math.floor(durationMs * 0.5)];
  }

  const times: number[] = [];
  for (let index = 0; index < count; index++) {
    times.push(Math.floor(startMs + (spanMs * index) / (count - 1)));
  }
  return [...new Set(times)];
}

/** Read the actual file on each attempt, including a rebased offline queue file. */
async function withLoadedVideo<T>(
  uri: string,
  signal: AbortSignal | undefined,
  consume: (player: VideoPlayer, duration: number) => Promise<T>,
  metadataTimeoutMs = DEFAULT_METADATA_TIMEOUT_MS
): Promise<T> {
  if (signal?.aborted) throw createAbortError();
  // An empty player plus replaceAsync avoids synchronous asset loading on iOS.
  const player = createVideoPlayer(null);
  const subscriptions: Array<{ remove(): void }> = [];
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onAbort: (() => void) | undefined;
  try {
    const duration = await new Promise<number>((resolve, reject) => {
      let settled = false;
      const finish = (value?: number, error?: Error) => {
        if (settled) return;
        settled = true;
        if (error) reject(error);
        else {
          try {
            validateDurationSeconds(value!);
            resolve(value!);
          } catch (validationError) {
            reject(validationError);
          }
        }
      };
      subscriptions.push(
        player.addListener('sourceLoad', event => {
          // Clearing the empty source can emit its own metadata event.
          if (event.videoSource != null) finish(event.duration);
        })
      );
      subscriptions.push(
        player.addListener('statusChange', event => {
          if (event.status === 'error') finish(undefined, new Error('Unable to read video metadata'));
        })
      );
      timer = setTimeout(() => finish(undefined, new Error('Video metadata timed out')), metadataTimeoutMs);
      onAbort = () => finish(undefined, createAbortError());
      signal?.addEventListener('abort', onAbort, { once: true });
      if (signal?.aborted) {
        onAbort();
        return;
      }
      void player.replaceAsync(uri).then(
        () => {
          // Loading may finish after cancellation/sourceLoad already released it.
          if (settled) return;
          try {
            const loadedDuration = player.duration;
            if (loadedDuration > 0) finish(loadedDuration);
          } catch {
            finish(undefined, new Error('Unable to read video duration'));
          }
        },
        () => finish(undefined, new Error('Unable to load video'))
      );
    });
    return await consume(player, duration);
  } finally {
    if (timer) clearTimeout(timer);
    if (onAbort) signal?.removeEventListener('abort', onAbort);
    for (const subscription of subscriptions) {
      try {
        subscription.remove();
      } catch {
        /* Release the other listeners and player too. */
      }
    }
    player.release();
  }
}

async function encodeThumbnailsToJpeg(
  thumbnails: VideoThumbnail[],
  times: number[],
  signal: AbortSignal | undefined,
  compress: number,
  onFrameProgress?: (done: number, total: number) => void,
  allowPartial = false
): Promise<VideoFrameSample[]> {
  const { ImageManipulator, SaveFormat } = require('expo-image-manipulator') as typeof import('expo-image-manipulator');
  if (thumbnails.length === 0 || (!allowPartial && thumbnails.length !== times.length)) {
    throw new Error('Incomplete video frames');
  }
  const frames: VideoFrameSample[] = [];
  const totalCount = thumbnails.length;
  for (let index = 0; index < thumbnails.length; index++) {
    if (signal?.aborted) throw createAbortError();
    const thumb = thumbnails[index] as VideoThumbnail & { requestedTime?: number; actualTime?: number };
    const context = ImageManipulator.manipulate(thumb);
    let image: Awaited<ReturnType<typeof context.renderAsync>> | undefined;
    let temporary: string | undefined;
    try {
      image = await context.renderAsync();
      const saved = await image.saveAsync({ format: SaveFormat.JPEG, compress, base64: true });
      temporary = saved.uri;
      if (!saved.base64) throw new Error('Video frame encoding failed');
      if (signal?.aborted) throw createAbortError();
      const thumbTimeMs =
        typeof thumb?.requestedTime === 'number' && Number.isFinite(thumb.requestedTime) && thumb.requestedTime >= 0
          ? Math.round(thumb.requestedTime * 1000)
          : times[Math.min(index, times.length - 1)];
      frames.push({ timeMs: thumbTimeMs, base64: saved.base64 });
      onFrameProgress?.(index + 1, totalCount);
    } catch (error: any) {
      if (!allowPartial || error?.name === 'AbortError' || signal?.aborted) {
        throw error;
      }
      console.warn(`Skipping failed wardrobe frame encode at index ${index}:`, error);
    } finally {
      image?.release();
      context.release();
      if (temporary) await FileSystem.deleteAsync(temporary, { idempotent: true });
    }
  }
  if (signal?.aborted) throw createAbortError();
  if (frames.length === 0) throw new Error('Incomplete video frames');
  return frames;
}

async function extractWardrobeFramesWithFallbackThumbnails(
  uri: string,
  times: number[],
  maxDimension: number,
  signal: AbortSignal | undefined,
  onFrameProgress?: (done: number, total: number) => void
): Promise<VideoFrameSample[]> {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const VideoThumbnails = require('expo-video-thumbnails') as typeof import('expo-video-thumbnails');
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { ImageManipulator, SaveFormat } = require('expo-image-manipulator') as typeof import('expo-image-manipulator');
  const frames: VideoFrameSample[] = [];
  for (let index = 0; index < times.length; index++) {
    if (signal?.aborted) throw createAbortError();
    const time = times[index];
    let thumbUri: string | undefined;
    let resizedUri: string | undefined;
    try {
      const thumb = await VideoThumbnails.getThumbnailAsync(uri, { time, quality: 0.85 });
      thumbUri = thumb?.uri;
      if (!thumbUri) continue;
      if (signal?.aborted) throw createAbortError();

      let base64: string | undefined;
      if (typeof ImageManipulator?.manipulate === 'function') {
        try {
          const context = ImageManipulator.manipulate(thumbUri);
          let rendered: Awaited<ReturnType<typeof context.renderAsync>> | undefined;
          try {
            if (
              typeof thumb.width === 'number' &&
              typeof thumb.height === 'number' &&
              Math.max(thumb.width, thumb.height) > maxDimension
            ) {
              context.resize(
                thumb.width >= thumb.height ? { width: maxDimension } : { height: maxDimension }
              );
            }
            rendered = await context.renderAsync();
            const saved = await rendered.saveAsync({ format: SaveFormat.JPEG, compress: 0.82, base64: true });
            resizedUri = saved.uri && saved.uri !== thumbUri ? saved.uri : undefined;
            base64 = saved.base64;
          } finally {
            rendered?.release();
            context.release();
          }
        } catch (manipulateErr: any) {
          if (manipulateErr?.name === 'AbortError' || signal?.aborted) throw manipulateErr;
          console.warn(`ImageManipulator failed on fallback thumbnail at ${time}ms, reading raw file:`, manipulateErr);
        }
      }
      if (!base64) {
        base64 = await FileSystem.readAsStringAsync(thumbUri, { encoding: 'base64' });
      }
      if (signal?.aborted) throw createAbortError();
      if (base64) {
        frames.push({ timeMs: time, base64 });
        onFrameProgress?.(frames.length, times.length);
      }
    } catch (error: any) {
      if (error?.name === 'AbortError' || signal?.aborted) throw error;
      console.warn(`Fallback thumbnail extraction failed at ${time}ms:`, error);
    } finally {
      if (resizedUri) await FileSystem.deleteAsync(resizedUri, { idempotent: true }).catch(() => undefined);
      if (thumbUri) await FileSystem.deleteAsync(thumbUri, { idempotent: true }).catch(() => undefined);
    }
  }
  if (signal?.aborted) throw createAbortError();
  if (frames.length === 0) throw new Error('Incomplete video frames');
  return frames;
}

export function readVideoSampleTimes(uri: string, signal?: AbortSignal): Promise<number[]> {
  return withLoadedVideo(uri, signal, async (_player, duration) => videoSampleTimes(duration));
}

export const VIDEO_CLASSIFICATION_MAX_EDGE = 768;

/** Android's deprecated thumbnail module selects keyframes; ExpoVideo selects closest frames. */
export function readAccurateVideoFrames(uri: string, signal?: AbortSignal): Promise<VideoFrameSample[]> {
  return withLoadedVideo(uri, signal, async (player, duration) => {
    const times = videoSampleTimes(duration);
    const thumbnails = await player.generateThumbnailsAsync(
      times.map(time => time / 1000),
      { maxWidth: VIDEO_CLASSIFICATION_MAX_EDGE, maxHeight: VIDEO_CLASSIFICATION_MAX_EDGE }
    );
    try {
      return await encodeThumbnailsToJpeg(thumbnails, times, signal, 0.9);
    } finally {
      for (const thumbnail of thumbnails) thumbnail.release();
    }
  });
}

function waitForWebVideoEvent(
  video: HTMLVideoElement,
  eventName: 'loadedmetadata' | 'seeked',
  timeoutMs: number,
  signal?: AbortSignal,
  isAlreadyReady?: () => boolean
): Promise<void> {
  if (signal?.aborted) return Promise.reject(createAbortError());
  if (isAlreadyReady?.()) return Promise.resolve();

  return new Promise<void>((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timer !== undefined) clearTimeout(timer);
      video.removeEventListener(eventName, onReady);
      video.removeEventListener('error', onError);
      signal?.removeEventListener('abort', onAbort);
    };

    const finish = (err?: Error) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (err) reject(err);
      else resolve();
    };

    const onReady = () => finish();
    const onError = () => finish(new Error(eventName === 'loadedmetadata' ? 'Unable to load video' : 'Unable to seek video frame'));
    const onAbort = () => finish(createAbortError());

    video.addEventListener(eventName, onReady, { once: true });
    video.addEventListener('error', onError, { once: true });
    signal?.addEventListener('abort', onAbort, { once: true });
    timer = setTimeout(
      () => finish(new Error(eventName === 'loadedmetadata' ? 'Video metadata timed out' : 'Video seek timed out')),
      timeoutMs
    );
  });
}

async function readWebWardrobeVideoFrames(
  uri: string,
  signal: AbortSignal | undefined,
  options?: ReadWardrobeVideoFramesOptions
): Promise<VideoFrameSample[]> {
  if (signal?.aborted) throw createAbortError();
  if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
    throw new Error('Web video extraction is unavailable in this environment');
  }

  const video = document.createElement('video');
  const canvas = document.createElement('canvas');
  video.preload = 'auto';
  video.muted = true;
  video.playsInline = true;
  if (!uri.startsWith('blob:') && !uri.startsWith('data:')) {
    video.crossOrigin = 'anonymous';
  }

  try {
    const metadataPromise = waitForWebVideoEvent(
      video,
      'loadedmetadata',
      10000,
      signal,
      () => video.readyState >= 1 && Number.isFinite(video.duration) && video.duration > 0
    );
    video.src = uri;
    video.load?.();
    await metadataPromise;

    if (signal?.aborted) throw createAbortError();

    const times = wardrobeVideoSampleTimes(video.duration, {
      targetIntervalMs: options?.targetIntervalMs,
      minFrames: options?.minFrames,
      maxFrames: options?.maxFrames,
    });

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!Number.isFinite(vw) || !Number.isFinite(vh) || vw <= 0 || vh <= 0) {
      throw new Error('Video dimensions unavailable');
    }

    const maxDimension =
      Number.isFinite(options?.maxDimension) && (options?.maxDimension ?? 0) > 0
        ? Math.round(options!.maxDimension!)
        : DEFAULT_WARDROBE_MAX_DIMENSION;
    const scale = Math.min(1, maxDimension / Math.max(vw, vh));
    canvas.width = Math.max(1, Math.round(vw * scale));
    canvas.height = Math.max(1, Math.round(vh * scale));

    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context unavailable');

    const frames: VideoFrameSample[] = [];
    for (let index = 0; index < times.length; index++) {
      if (signal?.aborted) throw createAbortError();
      const targetSec = times[index] / 1000;
      const alreadyAtTime = Math.abs(video.currentTime - targetSec) < 0.001 && video.readyState >= 2;
      if (!alreadyAtTime) {
        const seekPromise = waitForWebVideoEvent(video, 'seeked', 5000, signal);
        video.currentTime = targetSec;
        await seekPromise;
      }
      if (signal?.aborted) throw createAbortError();
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.88);
      const commaIndex = dataUrl.indexOf(',');
      const base64 = commaIndex >= 0 ? dataUrl.slice(commaIndex + 1) : dataUrl;
      if (!base64) throw new Error('Video frame encoding failed');
      frames.push({ timeMs: times[index], base64 });
      options?.onFrameProgress?.(index + 1, times.length);
    }

    if (signal?.aborted) throw createAbortError();
    return frames;
  } finally {
    canvas.width = 0;
    canvas.height = 0;
    try {
      video.pause?.();
      video.removeAttribute?.('src');
      video.src = '';
      video.load?.();
    } catch {
      /* Best-effort media element release. */
    }
  }
}

/** Sample full-video wardrobe frames on both native (ExpoVideo + ImageManipulator) and Web (<video> + <canvas>). */
export async function readWardrobeVideoFrames(
  uri: string,
  signal?: AbortSignal,
  options?: ReadWardrobeVideoFramesOptions
): Promise<VideoFrameSample[]> {
  if (signal?.aborted) throw createAbortError();
  if (Platform.OS === 'web') {
    return readWebWardrobeVideoFrames(uri, signal, options);
  }

  const maxDimension =
    Number.isFinite(options?.maxDimension) && (options?.maxDimension ?? 0) > 0
      ? Math.round(options!.maxDimension!)
      : DEFAULT_WARDROBE_MAX_DIMENSION;

  try {
    return await withLoadedVideo(
      uri,
      signal,
      async (player, duration) => {
        const times = wardrobeVideoSampleTimes(duration, {
          targetIntervalMs: options?.targetIntervalMs,
          minFrames: options?.minFrames,
          maxFrames: options?.maxFrames,
        });
        try {
          const thumbnails = await player.generateThumbnailsAsync(
            times.map(time => time / 1000),
            { maxWidth: maxDimension, maxHeight: maxDimension }
          );
          try {
            return await encodeThumbnailsToJpeg(thumbnails, times, signal, 0.82, options?.onFrameProgress, true);
          } finally {
            for (const thumbnail of thumbnails) thumbnail.release();
          }
        } catch (error: any) {
          if (error?.name === 'AbortError' || signal?.aborted) throw error;
          console.warn('ExpoVideo generateThumbnailsAsync failed, falling back to expo-video-thumbnails:', error);
          return await extractWardrobeFramesWithFallbackThumbnails(
            uri,
            times,
            maxDimension,
            signal,
            options?.onFrameProgress
          );
        }
      },
      WARDROBE_METADATA_TIMEOUT_MS
    );
  } catch (error: any) {
    if (error?.name === 'AbortError' || signal?.aborted) throw error;
    const fallbackTimes =
      typeof options?.fallbackDurationMs === 'number' &&
      Number.isFinite(options.fallbackDurationMs) &&
      options.fallbackDurationMs > 0
        ? wardrobeVideoSampleTimes(options.fallbackDurationMs / 1000, {
            targetIntervalMs: options?.targetIntervalMs,
            minFrames: options?.minFrames,
            maxFrames: options?.maxFrames,
          })
        : [500, 2000, 4000, 7000, 10000, 14000, 18000, 24000, 30000];
    console.warn('ExpoVideo metadata loading failed, falling back to expo-video-thumbnails:', error);
    return await extractWardrobeFramesWithFallbackThumbnails(
      uri,
      fallbackTimes,
      maxDimension,
      signal,
      options?.onFrameProgress
    );
  }
}
