import readinessLogger from '../utils/logger';
/**
 * ExternalAIService - Secure version using Supabase Edge Functions
 * API keys are stored in Supabase, never exposed to mobile app
 */

import { supabase } from '../../lib/supabase';

export interface ProcessingResult {
  errorMessage?: string;
  failureKind?: 'network' | 'timeout' | 'provider';
  success: boolean;
  imageUrl: string;
  cutoutUrl: string | null;
  enhancedUrl: string | null;
  normalizedUrl: string | null;
  classification: {
    category: string;
    section: string;
    confidence: number;
    attributes: { style: string; confidence?: number; color?: string; material?: string | null };
  } | null;
  description: string | null;
  steps: string[];
  processingTimeMs: number;
}

export interface DigitizedFrameItem {
  category: string;
  section: string;
  specificType: string;
  color: string;
  colorHex: string;
  pattern: string;
  material: string | null;
  style: string;
  description: string;
  confidence: number;
  bbox: [number, number, number, number];
  cropDataUrl: string;
}

export interface DigitizeFrameResult {
  frameIndex: number;
  timestampMs?: number;
  items: DigitizedFrameItem[];
}

export interface DigitizeFramesBatchResponse {
  success: true;
  frames: DigitizeFrameResult[];
}

type ProcessingOperation = 'all' | 'classify' | 'studio_photo';


export interface EnhancePhotoOptions {
  dewrinkle?: boolean;
  backgroundHex?: '#FFFFFF';
  outputFormat?: 'jpeg' | 'png';
  timeoutMs?: number;
}

export interface EnhancePhotoResult {
  success: boolean;
  enhancedImageDataUrl?: string;
  mimeType?: 'image/jpeg' | 'image/png';
  width?: number;
  height?: number;
  provider?: 'gemini' | 'vercel_studio' | 'replicate';
  dewrinkled?: boolean;
  backgroundHex?: '#FFFFFF';
  latencyMs?: number;
  error?: string;
  failureKind?: 'network' | 'timeout' | 'provider';
}

const WARDROBE_FRAME_CHUNK_SIZE = 6;

const createAbortError = (): Error =>
  Object.assign(new Error('AI request cancelled'), { name: 'AbortError' });

export const buildImageDataUrl = (imageBase64: string) =>
  imageBase64.startsWith('data:')
    ? imageBase64
    : `data:image/jpeg;base64,${imageBase64}`;

function classifyFailureKind(error: any): 'network' | 'timeout' | 'provider' {
  return /timeout|abort/i.test(error?.name || '') || /timeout/i.test(error?.message || '')
    ? 'timeout'
    : error?.name === 'FunctionsFetchError' || /network/i.test(error?.message || '')
      ? 'network'
      : 'provider';
}

async function throwEdgeFunctionError(operationName: string, error: any): Promise<never> {
  console.error(`[ExternalAI] Edge Function error for ${operationName}:`, error);
  // Supabase HTTP errors keep the server explanation in the response body.
  if (error.context && typeof error.context.json === 'function') {
    const details = await error.context.json().catch(() => null);
    if (typeof details?.error === 'string') throw new Error(details.error);
  }
  throw error;
}

/** Bound the complete SDK call, including a stalled response body or auth refresh. */
async function invokeWithDeadline(
  body: Record<string, unknown>,
  timeoutMs: number,
  externalSignal?: AbortSignal
) {
  if (externalSignal?.aborted) {
    throw createAbortError();
  }
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onExternalAbort: (() => void) | undefined;

  const deadline = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      const error = new Error('AI request timeout');
      error.name = 'TimeoutError';
      // Reject first so a transport-specific abort error cannot obscure the deadline.
      reject(error);
      controller.abort();
    }, timeoutMs);

    if (externalSignal) {
      onExternalAbort = () => {
        reject(createAbortError());
        controller.abort();
      };
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  });

  try {
    return await Promise.race([
      Promise.resolve().then(() => supabase.functions.invoke('ai-process', { body, signal: controller.signal })),
      deadline,
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
    if (externalSignal && onExternalAbort) {
      externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function normalizeDigitizedItem(raw: any, fallbackImage: string): DigitizedFrameItem {
  if (!raw || typeof raw !== 'object' || typeof raw.category !== 'string' || !raw.category.trim()) {
    throw new Error('Invalid wardrobe frame analysis');
  }
  const rawBbox = raw.bbox;
  if (
    !Array.isArray(rawBbox) ||
    rawBbox.length !== 4 ||
    rawBbox.some((coord: unknown) => typeof coord !== 'number' || !Number.isFinite(coord))
  ) {
    throw new Error('Invalid wardrobe frame analysis');
  }

  const x = clamp01(rawBbox[0]);
  const y = clamp01(rawBbox[1]);
  const w = Math.max(0.01, Math.min(1 - x, rawBbox[2]));
  const h = Math.max(0.01, Math.min(1 - y, rawBbox[3]));

  const cropDataUrl =
    typeof raw.cropDataUrl === 'string' && raw.cropDataUrl.startsWith('data:image/')
      ? raw.cropDataUrl
      : buildImageDataUrl(fallbackImage);

  const confidence =
    typeof raw.confidence === 'number' && Number.isFinite(raw.confidence)
      ? clamp01(raw.confidence)
      : 0.7;

  return {
    category: raw.category.trim(),
    section: typeof raw.section === 'string' && raw.section.trim() ? raw.section.trim() : 'other',
    specificType:
      typeof raw.specificType === 'string' && raw.specificType.trim()
        ? raw.specificType.trim()
        : raw.category.trim(),
    color: typeof raw.color === 'string' && raw.color.trim() ? raw.color.trim() : 'grey',
    colorHex: typeof raw.colorHex === 'string' && /^#[0-9a-f]{6}$/i.test(raw.colorHex.trim())
      ? raw.colorHex.trim().toUpperCase()
      : '#808080',
    pattern: typeof raw.pattern === 'string' && raw.pattern.trim() ? raw.pattern.trim() : 'solid',
    material: typeof raw.material === 'string' && raw.material.trim() ? raw.material.trim() : null,
    style: typeof raw.style === 'string' && raw.style.trim() ? raw.style.trim() : 'casual',
    description:
      typeof raw.description === 'string' && raw.description.trim()
        ? raw.description.trim()
        : `${raw.color || ''} ${raw.specificType || raw.category}`.trim(),
    confidence,
    bbox: [x, y, w, h],
    cropDataUrl,
  };
}

async function invokeProcessingOperation(
  imageBase64: string,
  operation: ProcessingOperation,
  steps: string[],
  fallbackSteps: string[] = ['error_fallback']
): Promise<ProcessingResult> {
  const startTime = Date.now();
  const operationName = operation === 'studio_photo' ? 'AI Studio Photo' : operation;

  if (__DEV__) readinessLogger.debug(String(`[ExternalAI] Starting ${operationName}...`), []);

  try {
    const { data, error } = await invokeWithDeadline({ image: imageBase64, operation }, operation === 'all' ? 180_000 : 60_000);

    if (error) {
      await throwEdgeFunctionError(operationName, error);
    }

    if (__DEV__) readinessLogger.debug(String(`[ExternalAI] ${operationName} response:`), [{
      success: data?.success,
      hasCutoutUrl: !!data?.cutoutUrl,
      hasClassification: !!data?.classification,
      hasEnhancedUrl: !!data?.enhancedUrl,
      error: data?.error,
      localCutoutError: data?.localCutoutError,
      nvidiaError: data?._nvidiaError,
    }]);

    if (!data?.success) {
      throw new Error(data?.error || 'AI processing failed');
    }

    const processingTimeMs = Date.now() - startTime;
    
    // Always return the original uploaded image — the AI only classifies the
    // clothing type; it never modifies or removes the background.
    const finalImage = buildImageDataUrl(imageBase64);

    return {
      success: true,
      imageUrl: finalImage,
      cutoutUrl: data.cutoutUrl || null,
      enhancedUrl: data.enhancedUrl || null,
      normalizedUrl: data.normalizedUrl || null,
      classification: data.classification || null,
      description: data.description || null,
      steps,
      processingTimeMs,
    };
  } catch (error: any) {
    console.error(`[ExternalAI] ${operationName} processing failed:`, error?.message || error);

    return {
      success: false,
      errorMessage: error?.message || 'AI processing failed',
      failureKind: classifyFailureKind(error),
      imageUrl: buildImageDataUrl(imageBase64),  // original photo is always preserved
      cutoutUrl: null,
      enhancedUrl: null,
      normalizedUrl: null,
      classification: null,
      description: null,
      steps: fallbackSteps,
      processingTimeMs: Date.now() - startTime,
    };
  }
}

export const ExternalAIService = {
  async enhancePhoto(
    imageBase64: string,
    options?: EnhancePhotoOptions
  ): Promise<EnhancePhotoResult> {
    const startTime = Date.now();
    if (!imageBase64 || !imageBase64.trim()) {
      return {
        success: false,
        error: 'Missing image payload',
        failureKind: 'provider',
        latencyMs: 0,
      };
    }

    const dewrinkle = options?.dewrinkle ?? true;
    const backgroundHex = options?.backgroundHex ?? '#FFFFFF';
    const outputFormat = options?.outputFormat ?? 'jpeg';
    const timeoutMs = options?.timeoutMs ?? 60_000;

    if (__DEV__) readinessLogger.debug(String('[ExternalAI] Starting enhance_photo...'), []);

    try {
      const { data, error } = await invokeWithDeadline(
        {
          image: imageBase64,
          imageBase64,
          operation: 'enhance_photo',
          dewrinkle,
          backgroundHex,
          outputFormat,
        },
        timeoutMs
      );

      if (error) {
        await throwEdgeFunctionError('enhance_photo', error);
      }

      const enhancedImageDataUrl =
        typeof data?.enhancedImageDataUrl === 'string' && data.enhancedImageDataUrl
          ? data.enhancedImageDataUrl
          : typeof data?.enhancedUrl === 'string' && data.enhancedUrl
            ? data.enhancedUrl
            : undefined;

      if (!data?.success || !enhancedImageDataUrl) {
        throw new Error(data?.error || 'enhance_unavailable');
      }

      const latencyMs = typeof data.latencyMs === 'number' ? data.latencyMs : Date.now() - startTime;
      const mimeType: 'image/jpeg' | 'image/png' =
        data.mimeType === 'image/png' || enhancedImageDataUrl.startsWith('data:image/png')
          ? 'image/png'
          : 'image/jpeg';

      return {
        success: true,
        enhancedImageDataUrl,
        mimeType,
        ...(typeof data.width === 'number' ? { width: data.width } : {}),
        ...(typeof data.height === 'number' ? { height: data.height } : {}),
        ...(data.provider === 'gemini' || data.provider === 'vercel_studio' || data.provider === 'replicate'
          ? { provider: data.provider }
          : {}),
        dewrinkled: typeof data.dewrinkled === 'boolean' ? data.dewrinkled : dewrinkle,
        backgroundHex: '#FFFFFF',
        latencyMs,
      };
    } catch (error: any) {
      console.error('[ExternalAI] enhance_photo processing failed:', error?.message || error);
      return {
        success: false,
        error: error?.message || 'enhance_unavailable',
        failureKind: classifyFailureKind(error),
        latencyMs: Date.now() - startTime,
      };
    }
  },

  async processVideoFrames(frames: string[]): Promise<ProcessingResult[]> {
    if (frames.length < 1 || frames.length > 3 || frames.some(frame => !frame.trim())) {
      throw new Error('Invalid video frames');
    }
    const started = Date.now();
    const { data, error } = await invokeWithDeadline({ operation: 'classify_frames', frames }, frames.length * 45_000 + 15_000);
    if (error) throw error;
    if (!data?.success || !Array.isArray(data.frames) || data.frames.length !== frames.length) {
      throw new Error('Incomplete video analysis');
    }
    return data.frames.map((frame: any, index: number) => {
      if (frame?.frameIndex !== index || !frame.classification) throw new Error('Invalid video analysis');
      return {
        success: true, imageUrl: buildImageDataUrl(frames[index]), cutoutUrl: null, enhancedUrl: null,
        normalizedUrl: null, classification: frame.classification, description: frame.description ?? null,
        steps: ['nvidia_classify'], processingTimeMs: Date.now() - started,
      };
    });
  },

  /**
   * Detect all garments across a wardrobe video's keyframes in chunks of up to 6 frames,
   * returning server-cropped garment data URLs and normalized bounding boxes.
   */
  async digitizeWardrobeFrames(
    frames: string[],
    timestampsMs?: number[],
    signal?: AbortSignal
  ): Promise<DigitizeFramesBatchResponse> {
    if (!Array.isArray(frames) || frames.length < 1 || frames.some(frame => typeof frame !== 'string' || !frame.trim())) {
      throw new Error('Invalid video frames');
    }
    if (
      timestampsMs !== undefined &&
      (!Array.isArray(timestampsMs) ||
        timestampsMs.length !== frames.length ||
        timestampsMs.some(ts => typeof ts !== 'number' || !Number.isFinite(ts) || ts < 0))
    ) {
      throw new Error('Invalid frame timestamps');
    }
    if (signal?.aborted) throw createAbortError();

    const aggregatedFrames: DigitizeFrameResult[] = [];

    for (let start = 0; start < frames.length; start += WARDROBE_FRAME_CHUNK_SIZE) {
      if (signal?.aborted) throw createAbortError();
      const chunkFrames = frames.slice(start, start + WARDROBE_FRAME_CHUNK_SIZE);
      const chunkTimestamps = timestampsMs?.slice(start, start + WARDROBE_FRAME_CHUNK_SIZE);

      const body: Record<string, unknown> = {
        operation: 'digitize_wardrobe_frames',
        frames: chunkFrames,
      };
      if (chunkTimestamps !== undefined) {
        body.timestampsMs = chunkTimestamps;
      }

      const timeoutMs = Math.max(60_000, chunkFrames.length * 30_000 + 15_000);
      const { data, error } = await invokeWithDeadline(body, timeoutMs, signal);

      if (error) {
        if (error.context && typeof error.context.json === 'function') {
          const details = await error.context.json().catch(() => null);
          if (typeof details?.error === 'string') {
            throw Object.assign(new Error(details.error), { name: error.name || 'Error' });
          }
        }
        throw error;
      }

      if (!data?.success || !Array.isArray(data.frames) || data.frames.length !== chunkFrames.length) {
        throw new Error(data?.error || 'Incomplete wardrobe video analysis');
      }

      const seenLocalIndices = new Set<number>();
      const chunkResults: DigitizeFrameResult[] = new Array(chunkFrames.length);

      for (const rawFrame of data.frames) {
        const localIndex = rawFrame?.frameIndex;
        if (
          typeof localIndex !== 'number' ||
          !Number.isInteger(localIndex) ||
          localIndex < 0 ||
          localIndex >= chunkFrames.length ||
          seenLocalIndices.has(localIndex) ||
          !Array.isArray(rawFrame.items)
        ) {
          throw new Error('Invalid wardrobe frame analysis');
        }
        seenLocalIndices.add(localIndex);

        const resolvedTimestamp =
          typeof rawFrame.timestampMs === 'number' && Number.isFinite(rawFrame.timestampMs)
            ? rawFrame.timestampMs
            : chunkTimestamps?.[localIndex];

        chunkResults[localIndex] = {
          frameIndex: start + localIndex,
          ...(resolvedTimestamp !== undefined ? { timestampMs: resolvedTimestamp } : {}),
          items: rawFrame.items.map((item: unknown) => normalizeDigitizedItem(item, chunkFrames[localIndex])),
        };
      }

      aggregatedFrames.push(...chunkResults);
    }

    return {
      success: true,
      frames: aggregatedFrames,
    };
  },

  /**
   * Process clothing image via Supabase Edge Function
   * API keys stay secure in Supabase, never reach mobile app
   */
  async processClothingImage(imageBase64: string): Promise<ProcessingResult> {
    return invokeProcessingOperation(
      imageBase64,
      'all',
      ['nvidia_classify', 'replicate_normalize_angle', 'replicate_remove_bg', 'replicate_iron_enhance']
    );
  },

  /**
   * Upload photo flow: classify the clothing type only.
   * The original photo is kept as-is — no background removal is performed.
   * Classification result is used to correctly categorise the item in the wardrobe.
   */
  async processStudioPhoto(imageBase64: string): Promise<ProcessingResult> {
    return invokeProcessingOperation(
      imageBase64,
      'classify',            // classify-only — no bg removal, no cutout
      ['nvidia_classify'],
    );
  },

  /**
   * Quick classification only (faster, no background removal)
   */
  async classifyOnly(imageBase64: string): Promise<ProcessingResult> {
    return invokeProcessingOperation(
      imageBase64,
      'classify',
      ['nvidia_classify'],
      ['error']
    );
  },
};

export default ExternalAIService;
