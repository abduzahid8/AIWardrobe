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
  cropSkipped?: boolean;
  cropFallbackReason?: string;
}

export interface DigitizeFrameResult {
  frameIndex: number;
  timestampMs?: number;
  items: DigitizedFrameItem[];
  failed?: boolean;
  error?: string;
}

export interface DigitizeFramesBatchResponse {
  success: true;
  frames: DigitizeFrameResult[];
  partial?: boolean;
  failedFrames?: number;
  cropBudgetExceeded?: boolean;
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

const WARDROBE_FRAME_CHUNK_SIZE = 8;

const createAbortError = (): Error =>
  Object.assign(new Error('AI request cancelled'), { name: 'AbortError' });

export const buildImageDataUrl = (imageBase64: string) =>
  imageBase64.startsWith('data:')
    ? imageBase64.replace(/^data:image\/jpg;/i, 'data:image/jpeg;')
    : `data:image/jpeg;base64,${imageBase64}`;

function classifyFailureKind(error: any): 'network' | 'timeout' | 'provider' {
  return /timeout|abort/i.test(error?.name || '') || /timeout/i.test(error?.message || '')
    ? 'timeout'
    : error?.name === 'FunctionsFetchError' || /network/i.test(error?.message || '')
      ? 'network'
      : 'provider';
}

async function extractEdgeFunctionError(error: any): Promise<Error & { status?: number; code?: string }> {
  const status = typeof error?.context?.status === 'number' ? error.context.status : undefined;
  let details: any = null;
  if (error?.context && typeof error.context.json === 'function') {
    details = await error.context.json().catch(() => null);
  }
  if (!details && error?.context && typeof error.context.text === 'function') {
    const rawText = await error.context.text().catch(() => '');
    if (rawText) {
      try {
        details = JSON.parse(rawText);
      } catch {
        details = null;
      }
    }
  }
  if (typeof details?.error === 'string' && details.error.trim()) {
    const errCode = details.error.trim();
    return Object.assign(new Error(errCode), {
      name: error?.name || 'Error',
      code: errCode,
      ...(status !== undefined ? { status } : {}),
    });
  }
  if (status !== undefined && error && typeof error === 'object') {
    return Object.assign(error instanceof Error ? error : new Error(String(error)), { status });
  }
  return error instanceof Error ? error : new Error(String(error || 'AI processing failed'));
}

async function throwEdgeFunctionError(operationName: string, error: any): Promise<never> {
  console.error(`[ExternalAI] Edge Function error for ${operationName}:`, error);
  throw await extractEdgeFunctionError(error);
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
    ...(raw.cropSkipped === true ? { cropSkipped: true } : {}),
    ...(typeof raw.cropFallbackReason === 'string' && raw.cropFallbackReason.trim()
      ? { cropFallbackReason: raw.cropFallbackReason.trim() }
      : {}),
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
    const timeoutMs = options?.timeoutMs ?? 90_000;

    if (__DEV__) readinessLogger.debug(String('[ExternalAI] Starting enhance_photo...'), []);

    try {
      const { data, error } = await invokeWithDeadline(
        {
          image: imageBase64,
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
   * Detect all garments across a wardrobe video's keyframes in chunks of up to 8 frames
   * (matching the server batch cap to minimize daily quota consumption per video),
   * returning server-cropped garment data URLs and normalized bounding boxes.
   */
  async digitizeWardrobeFrames(
    frames: string[],
    timestampsMs?: number[],
    signal?: AbortSignal,
    onChunkComplete?: (processedFrames: number, totalFrames: number) => void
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
    let totalFailedFrames = 0;
    let anyCropBudgetExceeded = false;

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

      const timeoutMs = Math.min(135_000, Math.max(60_000, chunkFrames.length * 16_000 + 15_000));
      let data: any;
      let error: any;
      try {
        ({ data, error } = await invokeWithDeadline(body, timeoutMs, signal));
      } catch (invokeErr: any) {
        if (invokeErr?.name === 'AbortError' || signal?.aborted) {
          throw invokeErr;
        }
        // Preserve earlier completed chunks if a later chunk stalls or loses connectivity and items were already found.
        if (start > 0 && aggregatedFrames.some(frame => frame.items.length > 0)) {
          console.warn('[ExternalAI] Later video chunk failed after prior detections; preserving completed chunks:', invokeErr?.message || invokeErr);
          break;
        }
        throw invokeErr;
      }

      if (error) {
        const parsedError = await extractEdgeFunctionError(error);
        const hasPriorDetections = start > 0 && aggregatedFrames.some(frame => frame.items.length > 0);
        const isQuotaOrRateLimit =
          parsedError.code === 'feature_limit_reached' ||
          parsedError.code === 'rate_limited' ||
          parsedError.status === 403 ||
          parsedError.status === 429;
        const isTransientLaterChunk =
          parsedError.code === 'ai_classification_unavailable' ||
          parsedError.status === 503 ||
          parsedError.status === 502 ||
          parsedError.status === 504 ||
          classifyFailureKind(parsedError) !== 'provider';

        if (hasPriorDetections && (isQuotaOrRateLimit || isTransientLaterChunk)) {
          console.warn('[ExternalAI] Stopping remaining video chunks cleanly after partial progress:', parsedError.message);
          break;
        }
        throw parsedError;
      }

      if (!data?.success || !Array.isArray(data.frames) || data.frames.length !== chunkFrames.length) {
        const chunkErr = new Error(data?.error || 'Incomplete wardrobe video analysis');
        if (
          start > 0 &&
          aggregatedFrames.some(frame => frame.items.length > 0) &&
          data?.error === 'ai_classification_unavailable'
        ) {
          console.warn('[ExternalAI] Later video chunk returned ai_classification_unavailable; preserving earlier chunks');
          break;
        }
        throw chunkErr;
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
          ...(rawFrame.failed === true
            ? {
                failed: true,
                ...(typeof rawFrame.error === 'string' && rawFrame.error.trim()
                  ? { error: rawFrame.error.trim() }
                  : {}),
              }
            : {}),
        };
        if (rawFrame.failed === true) {
          totalFailedFrames += 1;
        }
      }

      if (data.cropBudgetExceeded === true) {
        anyCropBudgetExceeded = true;
      }
      aggregatedFrames.push(...chunkResults);
      onChunkComplete?.(aggregatedFrames.length, frames.length);
    }

    return {
      success: true,
      frames: aggregatedFrames,
      ...(totalFailedFrames > 0 ? { partial: true, failedFrames: totalFailedFrames } : {}),
      ...(anyCropBudgetExceeded ? { cropBudgetExceeded: true } : {}),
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
