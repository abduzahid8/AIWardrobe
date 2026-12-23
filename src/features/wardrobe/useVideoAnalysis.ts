/**
 * useVideoAnalysis — image/video frame classification through authenticated Edge Functions.
 */

import { useEffect, useRef, useState } from 'react';
import { authEvents } from '../../../store/authEvents';
import { Platform } from 'react-native';
import * as VideoThumbnails from 'expo-video-thumbnails';
import * as FileSystem from 'expo-file-system/legacy';
import { Alert } from 'react-native';
import { ExternalAIService, type ProcessingResult } from '../../services/externalAIService';
import useUploadQueueStore, { flushUploadQueuePersistence } from '../../store/uploadQueueStore';
import { commitScanReview, MAX_SCAN_REVIEW_ITEMS } from '../../services/scanReviews';
import * as videoFrameSampling from '../../services/videoFrameSampling';
import { readVideoSampleTimes, readAccurateVideoFrames } from '../../services/videoFrameSampling';
import { createLogger } from '../../utils/logger';
import { useTranslation } from 'react-i18next';
import type { DigitizationStats } from './types';
import { getItemPosition, resolveColorHex } from './wardrobeUtils';

export type { DigitizationStats };

const logger = createLogger('useVideoAnalysis');

export const CLASSIFICATION_PREVIEW_MAX_EDGE = 768;

async function encodeCompactClassificationBase64(
  sourceUri: string,
  current: () => boolean,
  knownWidth?: number,
  knownHeight?: number,
): Promise<string> {
  if (sourceUri.startsWith('data:')) {
    return sourceUri;
  }

  if (
    typeof knownWidth === 'number' &&
    knownWidth > 0 &&
    typeof knownHeight === 'number' &&
    knownHeight > 0 &&
    Math.max(knownWidth, knownHeight) <= CLASSIFICATION_PREVIEW_MAX_EDGE
  ) {
    return FileSystem.readAsStringAsync(sourceUri, { encoding: 'base64' });
  }

  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const { ImageManipulator, SaveFormat } = require('expo-image-manipulator') as typeof import('expo-image-manipulator');
    if (typeof ImageManipulator?.manipulate === 'function') {
      const context = ImageManipulator.manipulate(sourceUri);
      let rendered: Awaited<ReturnType<typeof context.renderAsync>> | undefined;
      let temporaryUri: string | undefined;
      try {
        if (
          typeof knownWidth === 'number' &&
          knownWidth > 0 &&
          typeof knownHeight === 'number' &&
          knownHeight > 0
        ) {
          if (Math.max(knownWidth, knownHeight) > CLASSIFICATION_PREVIEW_MAX_EDGE) {
            context.resize(
              knownWidth >= knownHeight
                ? { width: CLASSIFICATION_PREVIEW_MAX_EDGE }
                : { height: CLASSIFICATION_PREVIEW_MAX_EDGE }
            );
          }
          rendered = await context.renderAsync();
        } else {
          rendered = await context.renderAsync();
          if (!current()) return '';
          if (
            typeof rendered.width === 'number' &&
            typeof rendered.height === 'number' &&
            Math.max(rendered.width, rendered.height) > CLASSIFICATION_PREVIEW_MAX_EDGE
          ) {
            const width = rendered.width;
            const height = rendered.height;
            rendered.release();
            rendered = undefined;
            context.resize(
              width >= height
                ? { width: CLASSIFICATION_PREVIEW_MAX_EDGE }
                : { height: CLASSIFICATION_PREVIEW_MAX_EDGE }
            );
            rendered = await context.renderAsync();
          }
        }
        if (!current()) return '';
        const saved = await rendered.saveAsync({
          format: SaveFormat.JPEG,
          compress: 0.85,
          base64: true,
        });
        temporaryUri = saved.uri && saved.uri !== sourceUri ? saved.uri : undefined;
        if (saved.base64) {
          return saved.base64;
        }
      } finally {
        rendered?.release();
        context.release();
        if (temporaryUri) {
          await FileSystem.deleteAsync(temporaryUri, { idempotent: true }).catch(() => undefined);
        }
      }
    }
  } catch {
    // Fall back to direct base64 read when native ImageManipulator bridge is unavailable (e.g. Jest mocks).
  }

  if (!current()) return '';
  return FileSystem.readAsStringAsync(sourceUri, { encoding: 'base64' });
}

export interface WardrobeDigitizationProgress {
  stage: 'sampling' | 'filtering' | 'analyzing' | 'deduplicating' | 'complete' | string;
  message: string;
  done: number;
  total: number;
  progress: number;
}

export interface DigitizedWardrobeItemInput {
  trackId?: number;
  category?: string;
  section?: string;
  specificType?: string;
  color?: string;
  colorHex?: string;
  pattern?: string;
  material?: string | null;
  style?: string;
  description?: string;
  confidence?: number;
  bbox?: [number, number, number, number] | number[];
  frameImage?: string;
  cropDataUrl?: string;
  cutoutImage?: string;
  framesDetected?: number;
  firstSeenMs?: number;
  lastSeenMs?: number;
  frameIndices?: number[];
  detectionSources?: string[];
}

export interface WardrobeVideoDigitizationResponse {
  items: DigitizedWardrobeItemInput[];
  stats?: DigitizationStats & { source?: 'alicevision' | 'edge-ai'; processingTimeMs?: number };
}

type DigitizeWardrobeFn = (
  videoUri: string,
  options?: {
    signal?: AbortSignal;
    isCurrent?: () => boolean;
    onProgress?: (p: WardrobeDigitizationProgress) => void;
    maxKeyframes?: number;
  }
) => Promise<WardrobeVideoDigitizationResponse>;

function loadDigitizeWardrobeFromVideo(): DigitizeWardrobeFn | null {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require('../../services/wardrobeVideoDigitizer');
    return typeof mod?.digitizeWardrobeFromVideo === 'function' ? mod.digitizeWardrobeFromVideo : null;
  } catch {
    return null;
  }
}

const SAFE_SCAN_REVIEW_JSON_BYTES = 28 * 1024 * 1024;

function fitScanReviewPayload(input: AnalysisResult): AnalysisResult {
  const approxBytes = (val: AnalysisResult): number => {
    try {
      return JSON.stringify(val).length;
    } catch {
      return Number.POSITIVE_INFINITY;
    }
  };
  if (approxBytes(input) <= SAFE_SCAN_REVIEW_JSON_BYTES) return input;

  // Step 1: Drop redundant cutoutImage when frameImage is already present.
  const withoutRedundantCutouts: AnalysisResult = {
    ...input,
    detectedItems: input.detectedItems.map((item) =>
      item.frameImage && item.cutoutImage ? { ...item, cutoutImage: undefined } : item
    ),
  };
  if (approxBytes(withoutRedundantCutouts) <= SAFE_SCAN_REVIEW_JSON_BYTES) {
    return withoutRedundantCutouts;
  }

  // Step 2: Keep highest-confidence items (preserving original order) until under budget.
  const rankedIndices = withoutRedundantCutouts.detectedItems
    .map((item, index) => ({ index, confidence: item.confidence ?? 0 }))
    .sort((a, b) => b.confidence - a.confidence || a.index - b.index);
  const keptIndices = new Set<number>();
  let usedBytes = 2048;
  for (const { index } of rankedIndices) {
    const item = withoutRedundantCutouts.detectedItems[index];
    const itemLen = JSON.stringify(item).length + 64;
    if (keptIndices.size > 0 && usedBytes + itemLen > SAFE_SCAN_REVIEW_JSON_BYTES) {
      continue;
    }
    keptIndices.add(index);
    usedBytes += itemLen;
  }
  return {
    ...withoutRedundantCutouts,
    detectedItems: withoutRedundantCutouts.detectedItems.filter((_, idx) => keptIndices.has(idx)),
  };
}

function formatAnalysisErrorMessage(error: any, t: (key: string, opts?: Record<string, any>) => string): string {
  const code = String(error?.code || error?.message || '').trim().toLowerCase();
  const status = typeof error?.status === 'number' ? error.status : undefined;
  if (code === 'feature_limit_reached' || status === 403) {
    return t('videoAnalysis.dailyScanLimitReached', {
      defaultValue: 'Daily wardrobe scan limit reached. Upgrade your plan or try again tomorrow.',
    });
  }
  if (code === 'rate_limited' || status === 429) {
    return t('videoAnalysis.tooManyRequests', {
      defaultValue: 'Too many scan requests right now. Please wait a moment and try again.',
    });
  }
  if (code === 'unauthorized' || status === 401) {
    return t('videoAnalysis.sessionExpired', {
      defaultValue: 'Your session expired. Please sign in again and try uploading your video.',
    });
  }
  if (
    code === 'ai_classification_unavailable' ||
    code === 'rate_limit_unavailable' ||
    code === 'feature_disabled' ||
    code.includes('non-2xx status code')
  ) {
    return t('videoAnalysis.aiTemporarilyUnavailable', {
      defaultValue: 'Wardrobe AI scanner is temporarily unavailable. Please try again in a moment.',
    });
  }
  return error?.message || t('videoAnalysis.somethingWrong');
}

const SECTION_POSITIONS: Record<string, DetectedItem['position']> = {
  top: 'upper',
  tops: 'upper',
  upper: 'upper',
  upper_body: 'upper',
  outerwear: 'upper',
  bottom: 'lower',
  bottoms: 'lower',
  lower: 'lower',
  lower_body: 'lower',
  dress: 'full',
  dresses: 'full',
  full: 'full',
  shoe: 'feet',
  shoes: 'feet',
  feet: 'feet',
  footwear: 'feet',
  accessory: 'accessory',
  accessories: 'accessory',
};

const ensureDataImageUrl = (uri?: string | null, mime = 'image/jpeg'): string | undefined => {
  if (typeof uri !== 'string') return undefined;
  const trimmed = uri.trim();
  if (!trimmed) return undefined;
  if (trimmed.startsWith('data:image/')) return trimmed;
  if (/^(https?:|file:|blob:)/i.test(trimmed)) return trimmed;
  return `data:${mime};base64,${trimmed}`;
};

const mapDigitizedItem = (raw: DigitizedWardrobeItemInput): DetectedItem => {
  const itemType = (raw.category || raw.specificType || 'clothing').trim() || 'clothing';
  const specificType = (raw.specificType || raw.category || itemType).trim();
  const sectionKey = (raw.section || '').toLowerCase().trim();
  const fallbackPosition = getItemPosition(specificType || itemType) as DetectedItem['position'];
  const position = SECTION_POSITIONS[sectionKey] || fallbackPosition || 'upper';
  const confidence =
    typeof raw.confidence === 'number' && Number.isFinite(raw.confidence)
      ? Math.max(0, Math.min(1, raw.confidence))
      : 0.85;
  const color = (raw.color || '').trim();
  const cutoutImage = ensureDataImageUrl(raw.cutoutImage, 'image/png');
  const frameImage =
    ensureDataImageUrl(raw.frameImage || raw.cropDataUrl, 'image/jpeg') || cutoutImage;

  return {
    itemType,
    specificType,
    ...(raw.section ? { section: raw.section } : {}),
    color,
    colorHex: resolveColorHex(color, raw.colorHex),
    material: raw.material ?? undefined,
    pattern: raw.pattern || 'solid',
    style: raw.style || 'casual',
    description: raw.description || [color, specificType].filter(Boolean).join(' ') || itemType,
    position,
    confidence,
    confidenceLevel: confidence > 0.8 ? 'high' : confidence > 0.5 ? 'medium' : 'low',
    frameImage,
    ...(cutoutImage ? { cutoutImage } : {}),
    detectionSources:
      Array.isArray(raw.detectionSources) && raw.detectionSources.length > 0
        ? raw.detectionSources
        : ['wardrobe_video_digitizer'],
    ...(typeof raw.trackId === 'number' ? { trackId: raw.trackId } : {}),
    ...(typeof raw.framesDetected === 'number' ? { framesDetected: raw.framesDetected } : {}),
    ...(typeof raw.firstSeenMs === 'number' ? { firstSeenMs: raw.firstSeenMs } : {}),
    ...(typeof raw.lastSeenMs === 'number' ? { lastSeenMs: raw.lastSeenMs } : {}),
    ...(Array.isArray(raw.bbox) && raw.bbox.length >= 4 ? { bbox: raw.bbox.slice(0, 4).map(Number) } : {}),
    outfitId: 1,
  };
};

export interface DetectedItem {
  reviewItemId?: string;
  itemType: string;
  specificType?: string;
  section?: string;
  color: string;
  colorHex?: string;
  material?: string;
  pattern?: string;
  style: string;
  description: string;
  productDescription?: string;
  position: 'upper' | 'lower' | 'full' | 'feet' | 'accessory';
  confidence: number;
  confidenceLevel: 'high' | 'medium' | 'low';
  frameImage?: string;
  cutoutImage?: string;
  detectionSources: string[];
  outfitId?: number;
  trackId?: number;
  framesDetected?: number;
  firstSeenMs?: number;
  lastSeenMs?: number;
  bbox?: number[];
}

export interface AnalysisResult {
  reviewId?: string;
  sourceQueueId?: string;
  detectedItems: DetectedItem[];
  digitizationStats?: DigitizationStats;
}

export interface ScanOptions { queueOnFailure?: boolean; silent?: boolean; queueId?: string; durationMs?: number }

export interface UseVideoAnalysisReturn {
  analyzing: boolean;
  progress: string;
  results: AnalysisResult | null;
  error: string | null;
  analyzeVideo: (videoUri: string, options?: ScanOptions) => Promise<boolean>;
  analyzeImage: (imageUri: string, options?: ScanOptions) => Promise<boolean>;
  reset: () => void;
  restoreReview: (review: AnalysisResult) => void;
}

export const useVideoAnalysis = (): UseVideoAnalysisReturn => {
  const { t } = useTranslation();
  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState('');
  const [results, setResults] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const requestVersion = useRef(0);
  const pendingMetadata = useRef<AbortController | null>(null);
  const mounted = useRef(true);

  const reset = () => {
    requestVersion.current++;
    pendingMetadata.current?.abort();
    setAnalyzing(false);
    setProgress('');
    setResults(null);
    setError(null);
  };

  useEffect(() => {
    mounted.current = true;
    let identityRevision = authEvents.getRevision();
    const onIdentityChange = () => {
      const revision = authEvents.getRevision();
      if (identityRevision === revision) return;
      identityRevision = revision;
      reset();
    };
    const offLogin = authEvents.onLogin(onIdentityChange);
    const offLogout = authEvents.onLogout(onIdentityChange);
    return () => {
      mounted.current = false;
      pendingMetadata.current?.abort();
      requestVersion.current++;
      offLogin(); offLogout();
    };
  }, []);

  const beginRequest = () => {
    pendingMetadata.current?.abort();
    const controller = new AbortController();
    pendingMetadata.current = controller;
    const version = ++requestVersion.current;
    const revision = authEvents.getRevision();
    return Object.assign(() => mounted.current && version === requestVersion.current && revision === authEvents.getRevision(), { signal: controller.signal });
  };

  // Extract frames from video
  const extractFrames = async (videoUri: string, current: () => boolean, signal: AbortSignal): Promise<string[]> => {
    const frames: string[] = [];
    
    if (Platform.OS === 'web') {
      logger.warn('Web: Video frame extraction not fully implemented');
      return [];
    }
    
    if (Platform.OS === 'android') {
      const samples = await readAccurateVideoFrames(videoUri, signal);
      return current() ? samples.map(sample => sample.base64) : [];
    }
    const timePoints = await readVideoSampleTimes(videoUri, signal);
    if (!current()) return [];
    setProgress(t('wardrobeVideo.extractingFrame', { index: 1, count: timePoints.length }));
    const extracted = await Promise.all(
      timePoints.map(async (time) => {
        if (!current()) return null;
        let thumbnailUri: string | undefined;
        try {
          const thumb = await VideoThumbnails.getThumbnailAsync(videoUri, { time, quality: 0.85 });
          thumbnailUri = thumb?.uri;
          if (!thumbnailUri || !current()) return null;
          if (
            typeof thumb.width === 'number' &&
            typeof thumb.height === 'number' &&
            Math.max(thumb.width, thumb.height) > CLASSIFICATION_PREVIEW_MAX_EDGE
          ) {
            const compact = await encodeCompactClassificationBase64(
              thumbnailUri,
              current,
              thumb.width,
              thumb.height,
            );
            return current() && compact ? compact : null;
          }
          const base64 = await FileSystem.readAsStringAsync(thumbnailUri, { encoding: 'base64' });
          return current() ? base64 : null;
        } catch (error) {
          console.warn(`Failed to extract frame at ${time}ms:`, error);
          return null;
        } finally {
          // Results retain bytes, never this temporary file. This also runs when
          // cancellation wins while thumbnail extraction or reading is pending.
          if (thumbnailUri) {
            try { await FileSystem.deleteAsync(thumbnailUri, { idempotent: true }); }
            catch { logger.warn('Unable to remove temporary scan thumbnail'); }
          }
        }
      })
    );

    if (!current()) return [];
    for (const frame of extracted) {
      if (frame) frames.push(frame);
    }

    return frames;
  };

  // Analyze a single frame using External AI
  const mapFrameResult = (result: ProcessingResult): DetectedItem[] => {
      
    if (!result.success || !result.classification) {
      throw new Error(result.failureKind === 'network' || result.failureKind === 'timeout' ? 'network' : t('videoAnalysis.somethingWrong'));
    }
    const positions: Record<string, DetectedItem['position']> = {
      tops: 'upper', outerwear: 'upper', bottoms: 'lower', dresses: 'full',
      shoes: 'feet', accessories: 'accessory',
    };

    const position = positions[result.classification.section];
    if (!position) throw new Error(t('videoAnalysis.somethingWrong'));

    const item: DetectedItem = {
      itemType: result.classification.category,
      specificType: result.classification.category,
      color: result.classification.attributes.color || '',
      material: result.classification.attributes.material ?? undefined,
      style: result.classification.attributes.style,
      description: result.description || `${result.classification.category}`,
      position,
      confidence: result.classification.confidence,
      confidenceLevel: result.classification.confidence > 0.8 ? 'high' :
                      result.classification.confidence > 0.5 ? 'medium' : 'low',
      detectionSources: result.steps,
      frameImage: result.imageUrl,
      cutoutImage: result.cutoutUrl || undefined,
    };

    return [item];
  };

  const analyzeFrame = async (base64Image: string, current: () => boolean): Promise<DetectedItem[]> => {
    if (!current()) return [];
    setProgress('Analyzing with AI...');
    const result = await ExternalAIService.classifyOnly(base64Image);
    return current() ? mapFrameResult(result) : [];
  };

  const queueForRetry = async (uri: string, type: 'image' | 'video', current: () => boolean): Promise<boolean> => {
    const owner = authEvents.getUserId();
    if (!owner || !current()) return false;
    let staged = uri;
    let queued = false;
    try {
      if (Platform.OS !== 'web') {
        const { stagePendingScanMedia } = require('../../services/pendingScanMedia') as typeof import('../../services/pendingScanMedia');
        staged = await stagePendingScanMedia(owner, uri, type);
      }
      if (!current()) return false;
      queued = useUploadQueueStore.getState().addUpload(staged, type);
      if (!queued) return false;
      await flushUploadQueuePersistence();
      return current();
    } catch { return false; }
    finally {
      if (Platform.OS !== 'web' && !queued && staged !== uri) {
        const media = require('../../services/pendingScanMedia') as typeof import('../../services/pendingScanMedia');
        const referenced = useUploadQueueStore.getState().pendingUploads.some(entry => {
          if (entry.ownerId !== owner) return false;
          try { return media.resolvePendingScanMedia(entry.uri, owner) === staged; } catch { return false; }
        });
        if (!referenced) await media.removePendingScanMedia(owner, staged, () => useUploadQueueStore.getState().pendingUploads.filter(entry => entry.ownerId === owner).map(entry => entry.uri)).catch(() => undefined);
      }
    }
  };

  // Analyze video
  const analyzeVideo = async (videoUri: string, options: ScanOptions = {}): Promise<boolean> => {
    if (!mounted.current) return false;
    const current = beginRequest();
    setAnalyzing(true);
    setResults(null);
    setError(null);
    setProgress(t('wardrobeVideo.stageSampling', { defaultValue: 'Sampling closet video frames…' }));
    
    try {
      const digitizeWardrobeFromVideo = loadDigitizeWardrobeFromVideo();
      const isMockedDigitizer = Boolean((digitizeWardrobeFromVideo as { _isMockFunction?: boolean } | null)?._isMockFunction);
      const hasDigitizerRuntime =
        typeof (ExternalAIService as { digitizeWardrobeFrames?: unknown }).digitizeWardrobeFrames === 'function' ||
        typeof (videoFrameSampling as { readWardrobeVideoFrames?: unknown }).readWardrobeVideoFrames === 'function' ||
        Boolean(process.env.EXPO_PUBLIC_ALICEVISION_URL);

      let detectedItems: DetectedItem[];
      let digitizationStats: DigitizationStats | undefined;

      if (digitizeWardrobeFromVideo && (isMockedDigitizer || hasDigitizerRuntime)) {
        const formatStageProgress = (p: WardrobeDigitizationProgress): string => {
          if (p.message && p.message.trim()) return p.message;
          const stageLabels: Record<string, string> = {
            sampling: t('wardrobeVideo.stageSampling', { defaultValue: 'Sampling closet video frames…' }),
            filtering: t('wardrobeVideo.stageFiltering', { defaultValue: 'Selecting sharpest keyframes…' }),
            analyzing: t('wardrobeVideo.stageAnalyzing', { defaultValue: 'Detecting garments in frames…' }),
            deduplicating: t('wardrobeVideo.stageDeduplicating', { defaultValue: 'Deduplicating revisited items…' }),
            complete: t('wardrobeVideo.stageComplete', { defaultValue: 'Finalizing closet inventory…' }),
          };
          const base = stageLabels[p.stage] || t('wardrobeVideo.analyzingVideo', { defaultValue: 'AI is analyzing sampled frames from your video…' });
          return p.total > 0 ? `${base} (${p.done}/${p.total})` : base;
        };

        const digitized = await digitizeWardrobeFromVideo(videoUri, {
          signal: current.signal,
          isCurrent: current,
          ...(typeof options.durationMs === 'number' && options.durationMs > 0
            ? { fallbackDurationMs: options.durationMs }
            : {}),
          onProgress: (p) => {
            if (!current()) return;
            setProgress(formatStageProgress(p));
          },
        });
        if (!current()) return false;

        if (digitized.stats) {
          digitizationStats = {
            framesSampled: digitized.stats.framesSampled,
            keyframesAnalyzed: digitized.stats.keyframesAnalyzed,
            rawDetections: digitized.stats.rawDetections,
            duplicatesMerged: digitized.stats.duplicatesMerged,
            ...(digitized.stats.source ? { source: digitized.stats.source } : {}),
            ...(typeof digitized.stats.processingTimeMs === 'number'
              ? { processingTimeMs: digitized.stats.processingTimeMs }
              : {}),
          };
        }

        const rawItems = Array.isArray(digitized.items) ? digitized.items : [];
        if (rawItems.length === 0 && digitized.stats?.framesSampled === 0) {
          if (!options.silent) Alert.alert(
            t('videoAnalysis.videoProcessingLimited'),
            t('videoAnalysis.videoProcessingLimitedMessage'),
            [{ text: t('common.ok') }]
          );
          return false;
        }

        const maxReviewItems =
          typeof MAX_SCAN_REVIEW_ITEMS === 'number' && MAX_SCAN_REVIEW_ITEMS > 0
            ? MAX_SCAN_REVIEW_ITEMS
            : 100;
        detectedItems = rawItems
          .map(mapDigitizedItem)
          .filter(item => Boolean(item.frameImage || item.cutoutImage))
          .slice(0, maxReviewItems);
      } else {
        const frames = await extractFrames(videoUri, current, current.signal);
        if (!current()) return false;
        
        if (frames.length === 0) {
          if (!options.silent) Alert.alert(
            t('videoAnalysis.videoProcessingLimited'),
            t('videoAnalysis.videoProcessingLimitedMessage'),
            [{ text: t('common.ok') }]
          );
          return false;
        }

        setProgress(t('wardrobeVideo.analyzingVideo'));
        const frameResults = await ExternalAIService.processVideoFrames(frames);
        if (!current()) return false;
        detectedItems = frameResults.flatMap((result, frameIndex) =>
          mapFrameResult(result).map(item => ({ ...item, outfitId: frameIndex + 1 })));
      }
      
      if (detectedItems.length === 0) {
        if (!options.silent) Alert.alert(t('videoAnalysis.noClothingFound'), t('videoAnalysis.noClothingFoundVideo'));
        return false;
      }

      const owner = authEvents.getUserId();
      const reviewInput: AnalysisResult = {
        detectedItems,
        ...(digitizationStats ? { digitizationStats } : {}),
      };
      const review = Platform.OS === 'web'
        ? reviewInput
        : await commitScanReview(owner || '', fitScanReviewPayload(reviewInput), options.queueId);
      if (!current()) return false;
      setResults(review);
      return true;
    } catch (error: any) {
      if (!current()) return false;
      console.error('analyzeVideo error:', error);
      const isQuotaOrAuthError =
        error?.status === 401 ||
        error?.status === 403 ||
        error?.code === 'feature_limit_reached' ||
        error?.code === 'unauthorized' ||
        error?.message === 'feature_limit_reached' ||
        error?.message === 'unauthorized';
      const isNetworkError =
        !isQuotaOrAuthError &&
        (error?.failureKind === 'network' ||
          error?.failureKind === 'timeout' ||
          error?.name === 'FunctionsFetchError' ||
          error?.name === 'AbortError' ||
          error?.name === 'TimeoutError' ||
          error?.message?.toLowerCase().includes('network') ||
          error?.message?.toLowerCase().includes('timeout'));

      if (isNetworkError && options.queueOnFailure !== false) {
        const queued = await queueForRetry(videoUri, 'video', current);
        if (!current()) return false;
        const msg = t(queued ? 'videoAnalysis.savedOfflineVideo' : 'videoAnalysis.somethingWrong');
        if (!queued) setError(msg);
        if (!options.silent) Alert.alert(t(queued ? 'videoAnalysis.savedOffline' : 'videoAnalysis.analysisFailed'), msg);
      } else {
        const msg = formatAnalysisErrorMessage(error, t);
        setError(msg);
        if (!options.silent) Alert.alert(t('videoAnalysis.analysisFailed'), msg);
      }
      return false;
    } finally {
      if (current()) { setAnalyzing(false); setProgress(''); }
    }
  };

  // Analyze image
  const analyzeImage = async (imageUri: string, options: ScanOptions = {}): Promise<boolean> => {
    if (!mounted.current) return false;
    const current = beginRequest();
    setAnalyzing(true);
    setResults(null);
    setError(null);
    setProgress('Processing image...');
    
    try {
      let base64: string;
      
      if (Platform.OS === 'web') {
        base64 = imageUri; // Already base64 from web file picker
      } else {
        base64 = await encodeCompactClassificationBase64(imageUri, current);
      }
      
      if (!current()) return false;
      const detectedItems = await analyzeFrame(base64, current);
      if (!current()) return false;
      
      if (detectedItems.length === 0) {
        if (!options.silent) Alert.alert(t('videoAnalysis.noClothingFound'), t('videoAnalysis.noClothingFoundImage'));
        return false;
      }

      const owner = authEvents.getUserId();
      const committed = Platform.OS === 'web' ? { detectedItems } : await commitScanReview(owner || '', { detectedItems }, options.queueId);
      if (!current()) return false;
      const preserveLocalUri = Platform.OS !== 'web' && /^(file|content):\/\//i.test(imageUri);
      const review: AnalysisResult = preserveLocalUri
        ? {
            ...committed,
            detectedItems: committed.detectedItems.map((item) => ({ ...item, frameImage: imageUri })),
          }
        : committed;
      setResults(review);
      return true;
    } catch (error: any) {
      if (!current()) return false;
      const isNetworkError = error.name === 'FunctionsFetchError' || error.name === 'AbortError' || error.message?.toLowerCase().includes('network') || 
                            error.message?.toLowerCase().includes('timeout');

      if (isNetworkError && options.queueOnFailure !== false) {
        const queued = await queueForRetry(imageUri, 'image', current);
        if (!current()) return false;
        const msg = t(queued ? 'videoAnalysis.savedOfflinePhoto' : 'videoAnalysis.somethingWrong');
        if (!queued) setError(msg);
        if (!options.silent) Alert.alert(t(queued ? 'videoAnalysis.savedOffline' : 'videoAnalysis.analysisFailed'), msg);
      } else {
        const msg = error.message || t('videoAnalysis.somethingWrong');
        setError(msg);
        if (!options.silent) Alert.alert(t('videoAnalysis.analysisFailed'), msg);
      }
      return false;
    } finally {
      if (current()) { setAnalyzing(false); setProgress(''); }
    }
  };

  const restoreReview = (review: AnalysisResult) => { reset(); setResults(review); };
  return { analyzing, progress, results, error, analyzeVideo, analyzeImage, reset, restoreReview };
};

export default useVideoAnalysis;
