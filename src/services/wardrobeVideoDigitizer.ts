/**
 * Wardrobe Video Digitizer
 *
 * End-to-end client-side closet walkthrough digitization pipeline:
 * 1. Checks optional local/remote AliceVision microservice (2.5s GET /health)
 *    and uses POST /digitize-frames when healthy.
 * 2. Otherwise runs full-video native/Web frame sampling -> quality/pan-aware
 *    keyframe selection -> chunked multi-garment Edge AI detection ->
 *    pan-compensated tracking & revisit deduplication.
 */

import { mapColorToId } from '../utils/mappingUtils';
import {
  buildImageDataUrl,
  ExternalAIService,
  type DigitizedFrameItem,
} from './externalAIService';
import {
  analyzeFrameQuality,
  colorHexDistance,
  dHashHammingDistance,
  spatialRgbDistance,
  selectDistinctSharpKeyframes,
  type FrameQualityMetrics,
} from './videoFrameQuality';
import { readWardrobeVideoFrames } from './videoFrameSampling';

export type WardrobeDigitizationStage =
  | 'sampling'
  | 'filtering'
  | 'analyzing'
  | 'deduplicating'
  | 'complete';

export interface WardrobeDigitizationProgress {
  stage: WardrobeDigitizationStage;
  message: string;
  done: number;
  total: number;
  /** Overall normalized fraction in 0..1 */
  progress: number;
}

export interface WardrobeDigitizationStats {
  framesSampled: number;
  keyframesAnalyzed: number;
  rawDetections: number;
  duplicatesMerged: number;
  source: 'alicevision' | 'edge-ai';
  processingTimeMs: number;
}

export interface DigitizedWardrobeItem {
  trackId: number;
  category: string;
  section: string;
  specificType: string;
  color: string;
  colorHex: string;
  pattern: string;
  material?: string;
  style: string;
  description: string;
  confidence: number;
  bbox: [number, number, number, number];
  frameImage: string;
  cropDataUrl: string;
  cutoutImage?: string;
  framesDetected: number;
  firstSeenMs: number;
  lastSeenMs: number;
  frameIndices: number[];
  detectionSources: string[];
}

export interface WardrobeVideoDigitizationResult {
  items: DigitizedWardrobeItem[];
  stats: WardrobeDigitizationStats;
}

export interface DigitizeWardrobeVideoOptions {
  signal?: AbortSignal;
  isCurrent?: () => boolean;
  onProgress?: (progress: WardrobeDigitizationProgress) => void;
  maxKeyframes?: number;
  fallbackDurationMs?: number;
}

export interface FrameGarmentObservationInput {
  category: string;
  section?: string;
  specificType?: string;
  color?: string;
  colorHex?: string;
  pattern?: string;
  material?: string | null;
  style?: string;
  description?: string;
  confidence?: number;
  bbox: [number, number, number, number];
  cropDataUrl?: string;
  cutoutImage?: string | null;
  sharpness?: number;
  detectionSources?: string[];
}

export interface FrameDetectionsInput {
  frameIndex: number;
  timestampMs?: number;
  frameBase64?: string;
  frameSharpness?: number;
  items: FrameGarmentObservationInput[];
}

export interface DeduplicateWardrobeResult {
  items: DigitizedWardrobeItem[];
  rawDetections: number;
  duplicatesMerged: number;
}

const DEFAULT_MAX_KEYFRAMES = 16;
const ALICEVISION_HEALTH_TIMEOUT_MS = 2500;
const ALICEVISION_DIGITIZE_TIMEOUT_MS = 180_000;

const CANONICAL_COLOR_HEX: Record<string, string> = {
  black: '#1A1A1A',
  white: '#F7F7F7',
  grey: '#808080',
  beige: '#D4B896',
  cream: '#F5EFE0',
  brown: '#6F4E37',
  red: '#C82829',
  pink: '#E88AA5',
  orange: '#E07020',
  yellow: '#E6B800',
  green: '#2E6F40',
  teal: '#1B7F79',
  blue: '#2B5EA8',
  navy: '#1B2A4A',
  purple: '#6B3FA0',
  multicolor: '#8B5CF6',
};

const VALID_SECTIONS = new Set([
  'tops',
  'bottoms',
  'dresses',
  'outerwear',
  'shoes',
  'accessories',
  'other',
]);

function createAbortError(): Error {
  return Object.assign(new Error('Video digitization cancelled'), { name: 'AbortError' });
}

function assertActive(signal?: AbortSignal, isCurrent?: () => boolean): void {
  if (signal?.aborted || isCurrent?.() === false) {
    throw createAbortError();
  }
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function normalizeBbox(raw: unknown): [number, number, number, number] {
  if (!Array.isArray(raw) || raw.length < 4) return [0.1, 0.1, 0.8, 0.8];
  const nums = raw.slice(0, 4).map(v => (typeof v === 'number' && Number.isFinite(v) ? v : 0));
  const x = clamp01(nums[0]);
  const y = clamp01(nums[1]);
  const w = Math.max(0.01, Math.min(1 - x, nums[2]));
  const h = Math.max(0.01, Math.min(1 - y, nums[3]));
  return [x, y, w, h];
}

function inferSection(section: string | undefined, category: string): string {
  const sec = (section || '').trim().toLowerCase();
  const cat = (category || '').trim().toLowerCase();

  if (/trouser|pant|jean|chino|slack|skirt|short|legging|jogger/.test(cat)) return 'bottoms';
  if (/blazer|coat|jacket|parka|trench|puffer|overcoat|vest|gilet/.test(cat)) return 'outerwear';
  if (/dress|jumpsuit|romper|gown/.test(cat)) return 'dresses';
  if (/shoe|sneaker|boot|sandal|loafer|moccasin|oxford|derby|heel|pump|flat/.test(cat)) return 'shoes';
  if (/bag|tote|backpack|purse|hat|cap|beanie|scarf|belt|watch|glasses|sunglasses|tie|jewelry/.test(cat)) {
    return 'accessories';
  }
  if (/shirt|t-shirt|tee|blouse|sweater|hoodie|cardigan|polo|top|tank|knit|sweatshirt/.test(cat)) {
    return 'tops';
  }
  if (VALID_SECTIONS.has(sec)) return sec;
  return 'tops';
}

function inferCanonicalColorFromHex(hex: string): string {
  let bestColor = 'grey';
  let bestDist = Infinity;
  for (const [name, canonicalHex] of Object.entries(CANONICAL_COLOR_HEX)) {
    if (name === 'multicolor') continue;
    const dist = colorHexDistance(hex, canonicalHex);
    if (dist < bestDist) {
      bestDist = dist;
      bestColor = name;
    }
  }
  return bestColor;
}

export function normalizeColorHex(colorName: string, explicitHex?: string | null): string {
  if (typeof explicitHex === 'string' && /^#[0-9a-f]{6}$/i.test(explicitHex.trim())) {
    return explicitHex.trim().toUpperCase();
  }
  const canonical = mapColorToId(colorName || '');
  return CANONICAL_COLOR_HEX[canonical] || '#808080';
}

function resolveCanonicalColor(colorName: string | undefined, colorHex: string): string {
  const raw = (colorName || '').trim().toLowerCase();
  if (!raw || raw === 'unknown' || raw === 'other' || raw === 'detected') {
    return inferCanonicalColorFromHex(colorHex);
  }
  const mapped = mapColorToId(raw);
  if (mapped === 'grey' && !/gr[ae]y|silver|slate/.test(raw)) {
    return inferCanonicalColorFromHex(colorHex);
  }
  return mapped;
}

function normalizePattern(pattern: string | undefined): string {
  const raw = (pattern || 'solid').trim().toLowerCase();
  if (/stripe/.test(raw)) return 'striped';
  if (/plaid|tartan/.test(raw)) return 'plaid';
  if (/check|gingham|houndstooth/.test(raw)) return 'checkered';
  if (/print|floral|graphic|pattern|polka|camo|leopard/.test(raw)) return 'printed';
  if (/textur|rib|cable|knit|quilted|corduroy|tweed|boucle/.test(raw)) return 'textured';
  return 'solid';
}

function normalizeTokenSet(value: string): Set<string> {
  const stopWords = new Set(['a', 'an', 'the', 'clothing', 'item', 'garment', 'apparel', 'wear']);
  const tokens = value
    .toLowerCase()
    .replace(/[_-]+/g, ' ')
    .split(/[^a-z0-9]+/)
    .map(t => t.trim())
    .filter(t => t.length >= 2 && !stopWords.has(t));
  return new Set(tokens);
}

function tokenOverlapScore(a: string, b: string): number {
  const setA = normalizeTokenSet(a);
  const setB = normalizeTokenSet(b);
  if (setA.size === 0 || setB.size === 0) return 0;
  let shared = 0;
  for (const tok of setA) {
    if (setB.has(tok)) shared++;
  }
  const union = setA.size + setB.size - shared;
  return union > 0 ? shared / union : 0;
}

function extractSubFamily(section: string, category: string, specificType: string): string | null {
  const text = `${category} ${specificType}`.toLowerCase();
  if (section === 'accessories') {
    if (/bag|tote|backpack|purse|handbag|clutch|satchel|crossbody/.test(text)) return 'bag';
    if (/hat|cap|beanie|fedora|beret/.test(text)) return 'hat';
    if (/belt/.test(text)) return 'belt';
    if (/scarf|shawl/.test(text)) return 'scarf';
    if (/watch/.test(text)) return 'watch';
    if (/glass|sunglass/.test(text)) return 'glasses';
    if (/tie|bowtie/.test(text)) return 'tie';
    return null;
  }
  if (section === 'shoes') {
    if (/sneaker|trainer|running/.test(text)) return 'sneaker';
    if (/boot|chelsea|chukka/.test(text)) return 'boot';
    if (/loafer|moccasin|driver/.test(text)) return 'loafer';
    if (/oxford|derby|brogue|dress shoe/.test(text)) return 'dress_shoe';
    if (/sandal|slide|flip/.test(text)) return 'sandal';
    if (/heel|pump|stiletto/.test(text)) return 'heel';
    return null;
  }
  if (section === 'bottoms') {
    if (/jean|denim/.test(text)) return 'jeans';
    if (/short/.test(text)) return 'shorts';
    if (/skirt/.test(text)) return 'skirt';
    if (/legging/.test(text)) return 'leggings';
    if (/jogger|sweatpant/.test(text)) return 'joggers';
    if (/chino|trouser|dress pant|slack/.test(text)) return 'tailored_pants';
    if (/pant/.test(text)) return 'pants';
    return null;
  }
  if (section === 'tops') {
    if (/t-shirt|tee|tshirt/.test(text)) return 'tshirt';
    if (/hoodie|sweatshirt/.test(text)) return 'hoodie';
    if (/cardigan/.test(text)) return 'cardigan';
    if (/sweater|knit|pullover|jumper|turtleneck/.test(text)) return 'sweater';
    if (/polo/.test(text)) return 'polo';
    if (/tank|camisole/.test(text)) return 'tank';
    if (/blouse/.test(text)) return 'blouse';
    if (/shirt|oxford|button|flannel/.test(text)) return 'shirt';
    return null;
  }
  if (section === 'outerwear') {
    if (/blazer|sport coat|suit jacket/.test(text)) return 'blazer';
    if (/trench|overcoat|peacoat|coat/.test(text)) return 'coat';
    if (/puffer|down|parka/.test(text)) return 'puffer';
    if (/vest|gilet/.test(text)) return 'vest';
    if (/denim jacket|trucker/.test(text)) return 'denim_jacket';
    if (/leather|moto|biker/.test(text)) return 'leather_jacket';
    if (/jacket|bomber|windbreaker/.test(text)) return 'jacket';
    return null;
  }
  return null;
}

function areSectionsAndTypesCompatible(
  secA: string,
  catA: string,
  specA: string,
  secB: string,
  catB: string,
  specB: string
): boolean {
  if (secA !== secB) {
    // Allow knitwear/cardigan/hoodie/flannel boundary between tops and outerwear only when types genuinely overlap.
    const topOuterPair =
      (secA === 'tops' && secB === 'outerwear') || (secA === 'outerwear' && secB === 'tops');
    if (!topOuterPair) return false;
    const text = `${catA} ${specA} ${catB} ${specB}`.toLowerCase();
    const boundaryLayer = /cardigan|sweater|hoodie|overshirt|shacket|knit|fleece|flannel|checkered|plaid/.test(text);
    const overlap = tokenOverlapScore(`${catA} ${specA}`, `${catB} ${specB}`);
    return boundaryLayer && overlap >= 0.3;
  }

  const famA = extractSubFamily(secA, catA, specA);
  const famB = extractSubFamily(secB, catB, specB);
  if (famA && famB && famA !== famB) {
    if (secA === 'tops') {
      return (
        (famA === 'shirt' && famB === 'polo') ||
        (famA === 'polo' && famB === 'shirt') ||
        (famA === 'sweater' && famB === 'cardigan') ||
        (famA === 'cardigan' && famB === 'sweater')
      );
    }
    // Generic 'pants' can match 'tailored_pants' or 'joggers', but never 'jeans' vs 'tailored_pants' or 'shorts'.
    if (secA === 'bottoms') {
      const genericPantsPair =
        (famA === 'pants' && (famB === 'tailored_pants' || famB === 'joggers' || famB === 'jeans')) ||
        (famB === 'pants' && (famA === 'tailored_pants' || famA === 'joggers' || famA === 'jeans'));
      return genericPantsPair;
    }
    if (secA === 'outerwear') {
      const genericJacketPair =
        (famA === 'jacket' &&
          (famB === 'blazer' ||
            famB === 'coat' ||
            famB === 'denim_jacket' ||
            famB === 'leather_jacket' ||
            famB === 'puffer')) ||
        (famB === 'jacket' &&
          (famA === 'blazer' ||
            famA === 'coat' ||
            famA === 'denim_jacket' ||
            famA === 'leather_jacket' ||
            famA === 'puffer'));
      return genericJacketPair;
    }
    return false;
  }

  return true;
}

function arePatternsCompatible(patA: string, patB: string): boolean {
  if (patA === patB) return true;
  if ((patA === 'solid' && patB === 'textured') || (patA === 'textured' && patB === 'solid')) return true;
  if ((patA === 'checkered' && patB === 'plaid') || (patA === 'plaid' && patB === 'checkered')) return true;
  return false;
}

const COMPATIBLE_COLOR_PAIRS: ReadonlyArray<readonly [string, string, number]> = [
  ['navy', 'blue', 105],
  ['white', 'cream', 75],
  ['cream', 'beige', 75],
  ['black', 'grey', 75],
  ['brown', 'beige', 85],
  ['brown', 'black', 110],
  ['brown', 'red', 95],
  ['red', 'pink', 110],
  ['purple', 'pink', 110],
  ['red', 'orange', 95],
  ['green', 'teal', 75],
  ['blue', 'teal', 75],
];

const COMPATIBLE_COLOR_THRESHOLDS = new Map<string, number>(
  COMPATIBLE_COLOR_PAIRS.map(([a, b, threshold]) => [colorPairKey(a, b), threshold])
);

function colorPairKey(a: string, b: string): string {
  return a < b ? `${a}|${b}` : `${b}|${a}`;
}

function areColorsCompatible(
  colorA: string,
  hexA: string,
  colorB: string,
  hexB: string,
  patternA?: string,
  patternB?: string
): boolean {
  const hexDist = colorHexDistance(hexA, hexB);
  if (colorA === colorB) {
    return hexDist <= 145;
  }
  if (
    (colorA === 'multicolor' || colorB === 'multicolor') &&
    ((patternA && /checkered|plaid|striped|printed/.test(patternA)) ||
      (patternB && /checkered|plaid|striped|printed/.test(patternB)))
  ) {
    return hexDist <= 135;
  }
  const threshold = COMPATIBLE_COLOR_THRESHOLDS.get(colorPairKey(colorA, colorB));
  if (threshold === undefined) return false;
  return hexDist <= threshold;
}

function bboxIoU(a: readonly [number, number, number, number], b: readonly [number, number, number, number]): number {
  const xi1 = Math.max(a[0], b[0]);
  const yi1 = Math.max(a[1], b[1]);
  const xi2 = Math.min(a[0] + a[2], b[0] + b[2]);
  const yi2 = Math.min(a[1] + a[3], b[1] + b[3]);
  if (xi2 <= xi1 || yi2 <= yi1) return 0;
  const inter = (xi2 - xi1) * (yi2 - yi1);
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}

function computeUnclippedScore(bbox: readonly [number, number, number, number]): number {
  const [x, y, w, h] = bbox;
  const margins = [x, y, 1 - (x + w), 1 - (y + h)];
  let clippedCount = 0;
  for (const m of margins) {
    if (m < 0.02) clippedCount++;
  }
  if (clippedCount === 0) return 1.0;
  if (clippedCount === 1) return 0.55;
  return 0.25;
}

interface InternalObservation {
  frameIndex: number;
  timestampMs: number;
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
  cutoutImage?: string;
  quality: FrameQualityMetrics;
  sightingScore: number;
  unclippedScore: number;
  detectionSources: string[];
}

interface InternalTrack {
  id: number;
  observations: InternalObservation[];
  cannotLink: Set<number>;
  lastFrameIndex: number;
  lastBbox: [number, number, number, number];
  bestObservation: InternalObservation;
  consensus: {
    category: string;
    section: string;
    specificType: string;
    color: string;
    colorHex: string;
    pattern: string;
  };
}

function weightedMajority(
  observations: InternalObservation[],
  extract: (obs: InternalObservation) => string | null,
  fallback: string
): string {
  const scores = new Map<string, number>();
  for (const obs of observations) {
    const val = extract(obs);
    if (!val) continue;
    const weight = obs.unclippedScore * (0.4 + 0.6 * Math.max(0.1, obs.confidence));
    scores.set(val, (scores.get(val) ?? 0) + weight);
  }
  let bestVal = fallback;
  let bestScore = -1;
  for (const [val, score] of scores.entries()) {
    if (score > bestScore) {
      bestScore = score;
      bestVal = val;
    }
  }
  return bestVal;
}

function updateTrackSummary(track: InternalTrack): void {
  let best = track.observations[0];
  let latest = track.observations[0];
  for (const obs of track.observations) {
    if (obs.sightingScore > best.sightingScore) best = obs;
    if (obs.frameIndex >= latest.frameIndex) latest = obs;
  }
  track.bestObservation = best;
  track.lastFrameIndex = latest.frameIndex;
  track.lastBbox = latest.bbox;

  const category = weightedMajority(
    track.observations.filter(o => o.category.toLowerCase() !== 'clothing'),
    o => o.category,
    best.category
  );
  const section = weightedMajority(track.observations, o => o.section, best.section);
  const specificType = weightedMajority(track.observations, o => o.specificType, best.specificType);
  const color = weightedMajority(track.observations, o => o.color, best.color);
  const pattern = weightedMajority(track.observations, o => o.pattern, best.pattern);

  let hexSource = best;
  for (const obs of track.observations) {
    if (obs.color === color && obs.sightingScore >= hexSource.sightingScore) {
      hexSource = obs;
    }
  }
  const colorHex = normalizeColorHex(color, hexSource.colorHex);

  track.consensus = { category, section, specificType, color, colorHex, pattern };
}

function areObservationsHardCompatible(
  a: {
    section: string;
    category: string;
    specificType: string;
    color: string;
    colorHex: string;
    pattern: string;
    quality: FrameQualityMetrics;
  },
  b: {
    section: string;
    category: string;
    specificType: string;
    color: string;
    colorHex: string;
    pattern: string;
    quality: FrameQualityMetrics;
  },
  options?: { allowMinorPatternDrift?: boolean }
): boolean {
  if (!areSectionsAndTypesCompatible(a.section, a.category, a.specificType, b.section, b.category, b.specificType)) {
    return false;
  }
  if (!areColorsCompatible(a.color, a.colorHex, b.color, b.colorHex, a.pattern, b.pattern)) {
    return false;
  }
  if (!arePatternsCompatible(a.pattern, b.pattern)) {
    const isSolidVsStripeTrim =
      ((a.pattern === 'solid' || a.pattern === 'textured') && b.pattern === 'striped') ||
      ((b.pattern === 'solid' || b.pattern === 'textured') && a.pattern === 'striped');
    if (
      !(
        options?.allowMinorPatternDrift &&
        isSolidVsStripeTrim &&
        colorHexDistance(a.colorHex, b.colorHex) <= 105
      )
    ) {
      return false;
    }
  }
  if (a.quality.decodedFromJpeg && b.quality.decodedFromJpeg) {
    const pixelHexDist = colorHexDistance(a.quality.dominantColorHex, b.quality.dominantColorHex);
    const spatialDist = spatialRgbDistance(a.quality.spatialRgb, b.quality.spatialRgb);
    if (pixelHexDist > 140 && spatialDist > 0.24) {
      return false;
    }
  }
  return true;
}

function estimatePanShift(
  prevObs: InternalObservation[],
  currObs: InternalObservation[],
  frameStepGap: number
): { stepDx: number; stepDy: number } {
  const candidates: Array<{ dx: number; dy: number; visualWeight: number }> = [];

  for (const prev of prevObs) {
    const prevCx = prev.bbox[0] + prev.bbox[2] / 2;
    const prevCy = prev.bbox[1] + prev.bbox[3] / 2;
    const prevArea = prev.bbox[2] * prev.bbox[3];

    let bestMatchForPrev: { dx: number; dy: number; visualWeight: number; score: number } | null = null;

    for (const curr of currObs) {
      if (!areObservationsHardCompatible(prev, curr)) continue;
      const currArea = curr.bbox[2] * curr.bbox[3];
      const areaRatio = Math.max(prevArea, currArea) / Math.max(1e-5, Math.min(prevArea, currArea));
      if (areaRatio > 2.2) continue;

      const currCx = curr.bbox[0] + curr.bbox[2] / 2;
      const currCy = curr.bbox[1] + curr.bbox[3] / 2;
      const dx = currCx - prevCx;
      const dy = currCy - prevCy;
      if (Math.abs(dy) > 0.22 || Math.abs(dx) > 0.55) continue;

      let visualSim = 0.6;
      if (prev.quality.decodedFromJpeg && curr.quality.decodedFromJpeg) {
        const hamming = dHashHammingDistance(prev.quality.dHash, curr.quality.dHash);
        const spatialDist = spatialRgbDistance(prev.quality.spatialRgb, curr.quality.spatialRgb);
        visualSim = 0.6 * (1 - hamming / 64) + 0.4 * (1 - spatialDist);
      } else if (prev.cropDataUrl === curr.cropDataUrl) {
        visualSim = 1.0;
      }

      const proximity = 1 - Math.min(1, Math.hypot(dx, dy) / 0.6);
      const score = 0.6 * visualSim + 0.4 * proximity;
      if (!bestMatchForPrev || score > bestMatchForPrev.score) {
        bestMatchForPrev = { dx, dy, visualWeight: visualSim, score };
      }
    }

    if (bestMatchForPrev) {
      candidates.push({
        dx: bestMatchForPrev.dx,
        dy: bestMatchForPrev.dy,
        visualWeight: bestMatchForPrev.visualWeight,
      });
    }
  }

  if (candidates.length === 0) return { stepDx: 0, stepDy: 0 };
  const gap = Math.max(1, frameStepGap);
  const sortedDx = candidates.map(c => c.dx).sort((a, b) => a - b);
  const sortedDy = candidates.map(c => c.dy).sort((a, b) => a - b);
  const mid = Math.floor(sortedDx.length / 2);
  return { stepDx: sortedDx[mid] / gap, stepDy: sortedDy[mid] / gap };
}

/**
 * Deduplicate garment sightings across pan frames and closet revisits while
 * preventing false merges between distinct garments (e.g. white shirt vs blue
 * striped shirt, navy blazer vs navy pants, or two side-by-side shirts).
 */
export function deduplicateDetectedWardrobeItems(
  frameDetections: readonly FrameDetectionsInput[]
): DeduplicateWardrobeResult {
  const qualityCache = new Map<string, FrameQualityMetrics>();
  const getQuality = (dataUrl: string): FrameQualityMetrics => {
    const cached = qualityCache.get(dataUrl);
    if (cached) return cached;
    const metrics = analyzeFrameQuality(dataUrl);
    qualityCache.set(dataUrl, metrics);
    return metrics;
  };

  const sortedFrames = [...frameDetections].sort((a, b) => a.frameIndex - b.frameIndex);
  let rawDetections = 0;

  const normalizedByFrame: Array<{ frameIndex: number; observations: InternalObservation[] }> = [];

  for (const frame of sortedFrames) {
    const frameIdx = frame.frameIndex;
    const ts = typeof frame.timestampMs === 'number' && Number.isFinite(frame.timestampMs) ? frame.timestampMs : frameIdx * 1000;
    const items = Array.isArray(frame.items) ? frame.items : [];
    rawDetections += items.length;

    const frameObs: InternalObservation[] = [];
    for (const raw of items) {
      if (!raw || typeof raw.category !== 'string' || !raw.category.trim()) continue;
      const bbox = normalizeBbox(raw.bbox);
      const rawCrop =
        typeof raw.cropDataUrl === 'string' && raw.cropDataUrl.trim().length > 0
          ? raw.cropDataUrl.trim()
          : frame.frameBase64 || '';
      if (!rawCrop) continue;

      const cropDataUrl = buildImageDataUrl(rawCrop);
      const quality = getQuality(cropDataUrl);
      const colorHex = normalizeColorHex(raw.color || '', raw.colorHex);
      const color = resolveCanonicalColor(raw.color, colorHex);
      const section = inferSection(raw.section, raw.category);
      const specificType = (raw.specificType || raw.category).trim();
      const pattern = normalizePattern(raw.pattern);
      const confidence = typeof raw.confidence === 'number' && Number.isFinite(raw.confidence) ? clamp01(raw.confidence) : 0.7;
      const unclippedScore = computeUnclippedScore(bbox);
      const centerDist = Math.hypot(bbox[0] + bbox[2] / 2 - 0.5, bbox[1] + bbox[3] / 2 - 0.5);
      const centeringScore = Math.max(0.4, 1 - 0.35 * centerDist);
      const areaScore = Math.min(1, Math.sqrt(Math.max(0.01, bbox[2] * bbox[3]) / 0.25));

      const rawSharpness =
        typeof raw.sharpness === 'number' && Number.isFinite(raw.sharpness)
          ? raw.sharpness
          : quality.decodedFromJpeg && quality.sharpness > 0
            ? quality.sharpness
            : typeof frame.frameSharpness === 'number' && Number.isFinite(frame.frameSharpness)
              ? frame.frameSharpness
              : 100;
      const sharpnessFactor = 0.5 + Math.min(1.5, rawSharpness / 400);
      const sightingScore = unclippedScore * centeringScore * areaScore * (0.5 + 0.5 * confidence) * sharpnessFactor;

      const cutoutImage =
        typeof raw.cutoutImage === 'string' && raw.cutoutImage.trim().length > 0
          ? buildImageDataUrl(raw.cutoutImage.trim())
          : undefined;

      frameObs.push({
        frameIndex: frameIdx,
        timestampMs: ts,
        category: raw.category.trim(),
        section,
        specificType,
        color,
        colorHex,
        pattern,
        material: typeof raw.material === 'string' && raw.material.trim() ? raw.material.trim() : null,
        style: typeof raw.style === 'string' && raw.style.trim() ? raw.style.trim() : 'casual',
        description:
          typeof raw.description === 'string' && raw.description.trim()
            ? raw.description.trim()
            : `${color} ${specificType}`.trim(),
        confidence,
        bbox,
        cropDataUrl,
        ...(cutoutImage ? { cutoutImage } : {}),
        quality,
        sightingScore,
        unclippedScore,
        detectionSources: raw.detectionSources?.length ? [...raw.detectionSources] : ['nvidia_multigarment'],
      });
    }

    // Intra-frame NMS: collapse duplicate detector boxes on the exact same garment inside one frame.
    frameObs.sort((a, b) => b.sightingScore - a.sightingScore);
    const dedupedFrameObs: InternalObservation[] = [];
    for (const obs of frameObs) {
      const duplicate = dedupedFrameObs.some(
        existing => areObservationsHardCompatible(existing, obs) && bboxIoU(existing.bbox, obs.bbox) >= 0.65
      );
      if (!duplicate) dedupedFrameObs.push(obs);
    }

    normalizedByFrame.push({ frameIndex: frameIdx, observations: dedupedFrameObs });
  }

  // Stage 1: Pan-compensated sequential tracking across adjacent keyframes.
  const tracks: InternalTrack[] = [];
  let nextTrackId = 1;
  let prevFrameObs: InternalObservation[] = [];
  let prevFrameIdx = 0;

  for (const { frameIndex, observations } of normalizedByFrame) {
    if (observations.length === 0) continue;

    const { stepDx, stepDy } = estimatePanShift(prevFrameObs, observations, frameIndex - prevFrameIdx);
    const activeTracks = tracks.filter(t => frameIndex - t.lastFrameIndex <= 2 && t.lastFrameIndex < frameIndex);

    const candidates: Array<{ track: InternalTrack; obsIndex: number; score: number }> = [];

    for (const track of activeTracks) {
      const frameGap = Math.max(1, frameIndex - track.lastFrameIndex);
      const trackConsensusWithQuality = {
        ...track.consensus,
        quality: track.bestObservation.quality,
      };
      const shiftedCx = track.lastBbox[0] + track.lastBbox[2] / 2 + stepDx * frameGap;
      const shiftedCy = track.lastBbox[1] + track.lastBbox[3] / 2 + stepDy * frameGap;
      const shiftedBbox: [number, number, number, number] = [
        clamp01(track.lastBbox[0] + stepDx * frameGap),
        clamp01(track.lastBbox[1] + stepDy * frameGap),
        track.lastBbox[2],
        track.lastBbox[3],
      ];
      const rawCx = track.lastBbox[0] + track.lastBbox[2] / 2;
      const rawCy = track.lastBbox[1] + track.lastBbox[3] / 2;
      const trackArea = track.lastBbox[2] * track.lastBbox[3];
      const isPanning = Math.hypot(stepDx * frameGap, stepDy * frameGap) > 0.08;

      for (let obsIndex = 0; obsIndex < observations.length; obsIndex++) {
        const obs = observations[obsIndex];
        const obsArea = obs.bbox[2] * obs.bbox[3];
        const areaRatio = Math.max(trackArea, obsArea) / Math.max(1e-5, Math.min(trackArea, obsArea));
        if (areaRatio > 2.4) continue;

        const obsCx = obs.bbox[0] + obs.bbox[2] / 2;
        const obsCy = obs.bbox[1] + obs.bbox[3] / 2;
        const sIoU = bboxIoU(shiftedBbox, obs.bbox);
        const uIoU = bboxIoU(track.lastBbox, obs.bbox);
        const sDist = Math.hypot(shiftedCx - obsCx, shiftedCy - obsCy);
        const rDist = Math.hypot(rawCx - obsCx, rawCy - obsCy);

        if (sIoU < 0.12 && uIoU < 0.12 && sDist > 0.28 && rDist > 0.35) continue;

        if (
          !areObservationsHardCompatible(trackConsensusWithQuality, obs, {
            allowMinorPatternDrift: sIoU >= 0.25 || uIoU >= 0.25 || sDist <= 0.16,
          })
        ) {
          continue;
        }

        if (track.bestObservation.quality.decodedFromJpeg && obs.quality.decodedFromJpeg) {
          const hamming = dHashHammingDistance(track.bestObservation.quality.dHash, obs.quality.dHash);
          const spatialDist = spatialRgbDistance(track.bestObservation.quality.spatialRgb, obs.quality.spatialRgb);
          if (hamming > 28 && spatialDist > 0.26) continue;
        }

        const effectiveIoU = isPanning ? 0.85 * sIoU + 0.15 * uIoU : Math.max(sIoU, uIoU);
        const effectiveDist = isPanning ? sDist : Math.min(sDist, rDist);
        const spatialScore = 0.55 * effectiveIoU + 0.45 * Math.max(0, 1 - effectiveDist / 0.4);
        const typeScore = Math.max(
          tokenOverlapScore(track.consensus.specificType, obs.specificType),
          track.consensus.category.toLowerCase() === obs.category.toLowerCase() ? 0.85 : 0
        );
        const hexDist = colorHexDistance(track.consensus.colorHex, obs.colorHex);
        const colorScore = 1 - Math.min(1, hexDist / 150);

        let visualScore = 0.6;
        if (track.bestObservation.quality.decodedFromJpeg && obs.quality.decodedFromJpeg) {
          const hamming = dHashHammingDistance(track.bestObservation.quality.dHash, obs.quality.dHash);
          const spatialDist = spatialRgbDistance(track.bestObservation.quality.spatialRgb, obs.quality.spatialRgb);
          visualScore = 0.5 * (1 - hamming / 64) + 0.5 * (1 - spatialDist);
        } else if (track.bestObservation.cropDataUrl === obs.cropDataUrl) {
          visualScore = 1.0;
        }

        const totalScore =
          track.bestObservation.quality.decodedFromJpeg && obs.quality.decodedFromJpeg
            ? 0.35 * spatialScore + 0.2 * typeScore + 0.15 * colorScore + 0.3 * visualScore
            : 0.4 * spatialScore + 0.25 * typeScore + 0.2 * colorScore + 0.15 * visualScore;
        candidates.push({ track, obsIndex, score: totalScore });
      }
    }

    candidates.sort((a, b) => b.score - a.score);
    const matchedTracks = new Set<number>();
    const matchedObs = new Set<number>();
    const frameTracks: InternalTrack[] = [];

    for (const candidate of candidates) {
      if (matchedTracks.has(candidate.track.id) || matchedObs.has(candidate.obsIndex)) continue;
      matchedTracks.add(candidate.track.id);
      matchedObs.add(candidate.obsIndex);
      candidate.track.observations.push(observations[candidate.obsIndex]);
      updateTrackSummary(candidate.track);
      frameTracks.push(candidate.track);
    }

    for (let obsIndex = 0; obsIndex < observations.length; obsIndex++) {
      if (matchedObs.has(obsIndex)) continue;
      const obs = observations[obsIndex];
      const newTrack: InternalTrack = {
        id: nextTrackId++,
        observations: [obs],
        cannotLink: new Set<number>(),
        lastFrameIndex: obs.frameIndex,
        lastBbox: obs.bbox,
        bestObservation: obs,
        consensus: {
          category: obs.category,
          section: obs.section,
          specificType: obs.specificType,
          color: obs.color,
          colorHex: obs.colorHex,
          pattern: obs.pattern,
        },
      };
      tracks.push(newTrack);
      frameTracks.push(newTrack);
    }

    // Co-occurring garments in the same frame must never merge during revisit Re-ID.
    for (let i = 0; i < frameTracks.length; i++) {
      for (let j = i + 1; j < frameTracks.length; j++) {
        frameTracks[i].cannotLink.add(frameTracks[j].id);
        frameTracks[j].cannotLink.add(frameTracks[i].id);
      }
    }

    prevFrameObs = observations;
    prevFrameIdx = frameIndex;
  }

  // Stage 2: Revisit Re-ID merging across non-overlapping, non-conflicting tracks.
  const revisitPairs: Array<{ trackA: InternalTrack; trackB: InternalTrack; score: number }> = [];

  for (let i = 0; i < tracks.length; i++) {
    for (let j = i + 1; j < tracks.length; j++) {
      const trackA = tracks[i];
      const trackB = tracks[j];
      if (trackA.cannotLink.has(trackB.id) || trackB.cannotLink.has(trackA.id)) continue;

      const framesA = new Set(trackA.observations.map(o => o.frameIndex));
      if (trackB.observations.some(o => framesA.has(o.frameIndex))) continue;

      const summaryA = { ...trackA.consensus, quality: trackA.bestObservation.quality };
      const summaryB = { ...trackB.consensus, quality: trackB.bestObservation.quality };

      const bothDecoded =
        trackA.bestObservation.quality.decodedFromJpeg && trackB.bestObservation.quality.decodedFromJpeg;
      let hamming = 0;
      let spatialDist = 0;
      let domHexDist = 0;
      if (bothDecoded) {
        hamming = dHashHammingDistance(trackA.bestObservation.quality.dHash, trackB.bestObservation.quality.dHash);
        spatialDist = spatialRgbDistance(
          trackA.bestObservation.quality.spatialRgb,
          trackB.bestObservation.quality.spatialRgb
        );
        domHexDist = colorHexDistance(
          trackA.bestObservation.quality.dominantColorHex,
          trackB.bestObservation.quality.dominantColorHex
        );
        if (domHexDist > 110) continue;
        // Flat low-contrast solid garments can flip dHash bits under blur; keep if 3x3 spatial RGB stays very close.
        if ((hamming > 24 && spatialDist > 0.08) || (hamming > 20 && spatialDist > 0.18)) continue;
      }

      if (
        !areObservationsHardCompatible(summaryA, summaryB, {
          allowMinorPatternDrift: bothDecoded && spatialDist <= 0.14 && domHexDist <= 70 && hamming <= 22,
        })
      ) {
        continue;
      }

      const famA = extractSubFamily(trackA.consensus.section, trackA.consensus.category, trackA.consensus.specificType);
      const famB = extractSubFamily(trackB.consensus.section, trackB.consensus.category, trackB.consensus.specificType);
      const famBonus = famA && famB ? (famA === famB ? 0.8 : 0.6) : 0;
      const typeOverlap = Math.max(
        tokenOverlapScore(trackA.consensus.specificType, trackB.consensus.specificType),
        trackA.consensus.category.toLowerCase() === trackB.consensus.category.toLowerCase() ? 0.8 : 0,
        famBonus
      );
      if (typeOverlap < 0.5) continue;

      const hexDist = colorHexDistance(trackA.consensus.colorHex, trackB.consensus.colorHex);
      let visualScore = 0.65;

      if (bothDecoded) {
        visualScore = 0.55 * (1 - hamming / 64) + 0.45 * (1 - spatialDist);
      } else {
        // Without real JPEG pixel hashes, require strict attribute agreement for non-adjacent revisit merges.
        if (
          trackA.consensus.color !== trackB.consensus.color ||
          trackA.consensus.pattern !== trackB.consensus.pattern ||
          hexDist > 75
        ) {
          continue;
        }
        if (trackA.bestObservation.cropDataUrl === trackB.bestObservation.cropDataUrl) {
          visualScore = 1.0;
        }
      }

      const colorScore = 1 - Math.min(1, hexDist / 120);
      const revisitScore = 0.4 * visualScore + 0.35 * typeOverlap + 0.25 * colorScore;
      revisitPairs.push({ trackA, trackB, score: revisitScore });
    }
  }

  revisitPairs.sort((a, b) => b.score - a.score);
  const parent = new Map<number, number>(tracks.map(t => [t.id, t.id]));
  const findRoot = (id: number): number => {
    let curr = id;
    while (parent.get(curr) !== curr) {
      curr = parent.get(curr)!;
    }
    return curr;
  };
  const trackById = new Map<number, InternalTrack>(tracks.map(t => [t.id, t]));

  for (const pair of revisitPairs) {
    const rootAId = findRoot(pair.trackA.id);
    const rootBId = findRoot(pair.trackB.id);
    if (rootAId === rootBId) continue;

    const rootA = trackById.get(rootAId)!;
    const rootB = trackById.get(rootBId)!;
    if (rootA.cannotLink.has(rootBId) || rootB.cannotLink.has(rootAId)) continue;

    const framesA = new Set(rootA.observations.map(o => o.frameIndex));
    if (rootB.observations.some(o => framesA.has(o.frameIndex))) continue;

    // Merge rootB into rootA
    rootA.observations.push(...rootB.observations);
    for (const conflictId of rootB.cannotLink) {
      const conflictRoot = findRoot(conflictId);
      if (conflictRoot !== rootAId) {
        rootA.cannotLink.add(conflictRoot);
        trackById.get(conflictRoot)?.cannotLink.add(rootAId);
      }
    }
    updateTrackSummary(rootA);
    parent.set(rootBId, rootAId);
  }

  const finalTracks = tracks.filter(t => findRoot(t.id) === t.id);

  const items: DigitizedWardrobeItem[] = finalTracks
    .map(track => {
      const best = track.bestObservation;
      const frameIndices = [...new Set(track.observations.map(o => o.frameIndex))].sort((a, b) => a - b);
      const timestamps = track.observations.map(o => o.timestampMs);
      const firstSeenMs = Math.min(...timestamps);
      const lastSeenMs = Math.max(...timestamps);

      const materialVote = weightedMajority(
        track.observations.filter(o => o.material != null && o.material.trim().length > 0),
        o => o.material,
        ''
      );
      const styleVote = weightedMajority(track.observations, o => o.style, best.style);

      let descSource = best;
      for (const obs of track.observations) {
        if (
          obs.category === track.consensus.category &&
          obs.color === track.consensus.color &&
          obs.sightingScore >= descSource.sightingScore
        ) {
          descSource = obs;
        }
      }

      let cutoutSource: InternalObservation | undefined;
      for (const obs of track.observations) {
        if (obs.cutoutImage && (!cutoutSource || obs.sightingScore > cutoutSource.sightingScore)) {
          cutoutSource = obs;
        }
      }

      const totalWeight = track.observations.reduce((acc, o) => acc + o.unclippedScore, 0);
      const weightedConf =
        totalWeight > 0
          ? track.observations.reduce((acc, o) => acc + o.confidence * o.unclippedScore, 0) / totalWeight
          : best.confidence;

      const detectionSources = [...new Set(track.observations.flatMap(o => o.detectionSources))];

      return {
        trackId: track.id,
        category: track.consensus.category,
        section: track.consensus.section,
        specificType: track.consensus.specificType,
        color: track.consensus.color,
        colorHex: track.consensus.colorHex,
        pattern: track.consensus.pattern,
        ...(materialVote ? { material: materialVote } : {}),
        style: styleVote,
        description: descSource.description,
        confidence: Math.round(clamp01(weightedConf) * 1000) / 1000,
        bbox: best.bbox,
        frameImage: best.cropDataUrl,
        cropDataUrl: best.cropDataUrl,
        ...(cutoutSource?.cutoutImage ? { cutoutImage: cutoutSource.cutoutImage } : {}),
        framesDetected: frameIndices.length,
        firstSeenMs,
        lastSeenMs,
        frameIndices,
        detectionSources,
      };
    })
    .sort((a, b) => a.firstSeenMs - b.firstSeenMs || a.bbox[0] - b.bbox[0])
    .map((item, idx) => ({ ...item, trackId: idx + 1 }));

  return {
    items,
    rawDetections,
    duplicatesMerged: Math.max(0, rawDetections - items.length),
  };
}

function getConfiguredAliceVisionUrl(): string {
  // Static dotted access so Metro inlines EXPO_PUBLIC_ALICEVISION_URL in release builds.
  const raw = process.env.EXPO_PUBLIC_ALICEVISION_URL;
  return typeof raw === 'string' ? raw.trim().replace(/\/+$/, '') : '';
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  externalSignal?: AbortSignal
): Promise<Response> {
  if (externalSignal?.aborted) throw createAbortError();
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onExternalAbort: (() => void) | undefined;

  const deadline = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      const err = Object.assign(new Error('Request timeout'), { name: 'TimeoutError' });
      reject(err);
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
      Promise.resolve().then(() => fetch(url, { ...init, signal: controller.signal })),
      deadline,
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
    if (externalSignal && onExternalAbort) {
      externalSignal.removeEventListener('abort', onExternalAbort);
    }
  }
}

async function checkAliceVisionHealthy(baseUrl: string, signal?: AbortSignal): Promise<boolean> {
  if (!baseUrl || typeof fetch !== 'function') return false;
  try {
    const res = await fetchWithTimeout(`${baseUrl}/health`, { method: 'GET' }, ALICEVISION_HEALTH_TIMEOUT_MS, signal);
    return res.ok;
  } catch (error: any) {
    if (error?.name === 'AbortError' && signal?.aborted) throw error;
    return false;
  }
}

function normalizeAliceVisionResult(
  payload: any,
  framesSampled: number,
  keyframesAnalyzed: number,
  fallbackFrameBase64: string,
  startedAt: number
): WardrobeVideoDigitizationResult | null {
  if (!payload || payload.success !== true || !Array.isArray(payload.items)) return null;

  const items: DigitizedWardrobeItem[] = [];
  for (let index = 0; index < payload.items.length; index++) {
    const raw = payload.items[index];
    if (!raw || typeof raw !== 'object') continue;
    const category = String(raw.category || raw.itemType || 'clothing').trim();
    const specificType = String(raw.specificType || raw.specific_type || category).trim();
    const section = inferSection(raw.section, category);
    const rawColorHex = raw.colorHex || raw.color_hex;
    const colorHex = normalizeColorHex(raw.color || raw.primaryColor || '', rawColorHex);
    const color = resolveCanonicalColor(raw.color || raw.primaryColor, colorHex);
    const pattern = normalizePattern(raw.pattern);
    const rawCrop = raw.cropDataUrl || raw.frameImage || raw.crop_base64 || fallbackFrameBase64;
    if (!rawCrop) continue;
    const cropDataUrl = buildImageDataUrl(String(rawCrop));
    const rawCutout = raw.cutoutImage || raw.cutoutDataUrl || raw.cutout_base64;
    const cutoutImage =
      typeof rawCutout === 'string' && rawCutout.trim().length > 0
        ? rawCutout.startsWith('data:image/')
          ? rawCutout.trim()
          : `data:image/png;base64,${rawCutout.trim()}`
        : undefined;
    const firstSeenMs = Number(raw.firstSeenMs ?? raw.first_seen_ms ?? 0) || 0;
    const lastSeenMs = Number(raw.lastSeenMs ?? raw.last_seen_ms ?? firstSeenMs) || firstSeenMs;
    const framesDetected = Math.max(1, Number(raw.framesDetected ?? raw.frames_detected ?? 1) || 1);
    const frameIndices = Array.isArray(raw.frameIndices ?? raw.frame_indices)
      ? (raw.frameIndices ?? raw.frame_indices).filter((n: unknown) => typeof n === 'number' && Number.isFinite(n))
      : [0];

    items.push({
      trackId: Number(raw.trackId ?? raw.track_id ?? index + 1) || index + 1,
      category,
      section,
      specificType,
      color,
      colorHex,
      pattern,
      ...(typeof raw.material === 'string' && raw.material.trim() ? { material: raw.material.trim() } : {}),
      style: typeof raw.style === 'string' && raw.style.trim() ? raw.style.trim() : 'casual',
      description:
        typeof raw.description === 'string' && raw.description.trim()
          ? raw.description.trim()
          : `${color} ${specificType}`.trim(),
      confidence:
        typeof raw.confidence === 'number' && Number.isFinite(raw.confidence) ? clamp01(raw.confidence) : 0.8,
      bbox: normalizeBbox(raw.bbox),
      frameImage: cropDataUrl,
      cropDataUrl,
      ...(cutoutImage ? { cutoutImage } : {}),
      framesDetected,
      firstSeenMs,
      lastSeenMs,
      frameIndices,
      detectionSources: Array.isArray(raw.detectionSources ?? raw.detection_sources)
        ? (raw.detectionSources ?? raw.detection_sources)
        : ['alicevision_video'],
    });
  }

  const statsRaw = payload.stats || {};
  const rawDetections = Number(statsRaw.rawDetections ?? statsRaw.raw_detections ?? items.length) || items.length;
  const duplicatesMerged =
    Number(statsRaw.duplicatesMerged ?? statsRaw.duplicates_merged ?? Math.max(0, rawDetections - items.length)) || 0;

  return {
    items,
    stats: {
      framesSampled: Number(statsRaw.framesSampled ?? statsRaw.frames_sampled ?? framesSampled) || framesSampled,
      keyframesAnalyzed:
        Number(statsRaw.keyframesAnalyzed ?? statsRaw.keyframes_analyzed ?? keyframesAnalyzed) || keyframesAnalyzed,
      rawDetections,
      duplicatesMerged: Math.max(0, duplicatesMerged),
      source: 'alicevision',
      processingTimeMs: Date.now() - startedAt,
    },
  };
}

const MAX_LOCAL_CROP_EDGE = 640;

async function applyLocalBboxCropsToUncroppedItems(
  items: DigitizedWardrobeItem[],
  signal?: AbortSignal
): Promise<DigitizedWardrobeItem[]> {
  const needsCrop = items.some(
    (item) =>
      item.cropDataUrl === item.frameImage &&
      (item.bbox[2] < 0.92 || item.bbox[3] < 0.92) &&
      typeof item.frameImage === 'string' &&
      item.frameImage.length > 0
  );
  if (!needsCrop) return items;

  let manip: typeof import('expo-image-manipulator') | null = null;
  let fsLegacy: typeof import('expo-file-system/legacy') | null = null;
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    manip = require('expo-image-manipulator') as typeof import('expo-image-manipulator');
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    fsLegacy = require('expo-file-system/legacy') as typeof import('expo-file-system/legacy');
  } catch {
    return items;
  }
  if (typeof manip?.ImageManipulator?.manipulate !== 'function') {
    return items;
  }

  const updated: DigitizedWardrobeItem[] = [];
  for (const item of items) {
    if (signal?.aborted) break;
    const isFullUncropped =
      item.cropDataUrl === item.frameImage && (item.bbox[2] < 0.92 || item.bbox[3] < 0.92);
    if (!isFullUncropped) {
      updated.push(item);
      continue;
    }

    const context: ReturnType<typeof manip.ImageManipulator.manipulate> = manip.ImageManipulator.manipulate(item.frameImage);
    let rendered: any;
    let tempUri: string | undefined;
    try {
      rendered = await context.renderAsync();
      const imgW = rendered.width;
      const imgH = rendered.height;
      rendered.release();
      rendered = undefined;

      if (typeof imgW === 'number' && typeof imgH === 'number' && imgW >= 32 && imgH >= 32) {
        const [bx, by, bw, bh] = normalizeBbox(item.bbox);
        const padX = bw * 0.06;
        const padY = bh * 0.06;
        const x1 = Math.max(0, Math.floor((bx - padX) * imgW));
        const y1 = Math.max(0, Math.floor((by - padY) * imgH));
        const x2 = Math.min(imgW, Math.ceil((bx + bw + padX) * imgW));
        const y2 = Math.min(imgH, Math.ceil((by + bh + padY) * imgH));
        const cropW = Math.max(Math.min(imgW, 32), x2 - x1);
        const cropH = Math.max(Math.min(imgH, 32), y2 - y1);
        const safeOriginX = Math.max(0, Math.min(imgW - cropW, x1));
        const safeOriginY = Math.max(0, Math.min(imgH - cropH, y1));

        context.crop({ originX: safeOriginX, originY: safeOriginY, width: cropW, height: cropH });
        if (Math.max(cropW, cropH) > MAX_LOCAL_CROP_EDGE) {
          context.resize(
            cropW >= cropH ? { width: MAX_LOCAL_CROP_EDGE } : { height: MAX_LOCAL_CROP_EDGE }
          );
        }
        rendered = await context.renderAsync();
        const saved = await rendered.saveAsync({
          format: manip.SaveFormat.JPEG,
          compress: 0.82,
          base64: true,
        });
        tempUri = saved?.uri;
        if (saved?.base64) {
          const croppedUrl = buildImageDataUrl(saved.base64);
          updated.push({ ...item, cropDataUrl: croppedUrl, frameImage: croppedUrl });
          continue;
        }
      }
      updated.push(item);
    } catch {
      updated.push(item);
    } finally {
      try { rendered?.release?.(); } catch { /* ignore */ }
      try { context?.release?.(); } catch { /* ignore */ }
      if (tempUri && fsLegacy?.deleteAsync) {
        await fsLegacy.deleteAsync(tempUri, { idempotent: true }).catch(() => undefined);
      }
    }
  }
  return updated.length === items.length ? updated : items;
}

/**
 * Digitize an entire closet walkthrough video into deduplicated wardrobe items.
 * Prefers a healthy AliceVision service when EXPO_PUBLIC_ALICEVISION_URL is set,
 * falling back seamlessly to full-video keyframe sampling + multi-garment Edge AI.
 */
export async function digitizeWardrobeFromVideo(
  videoUri: string,
  options?: DigitizeWardrobeVideoOptions
): Promise<WardrobeVideoDigitizationResult> {
  const startedAt = Date.now();
  const { signal, isCurrent, onProgress } = options ?? {};
  const maxKeyframes = Math.max(1, Math.min(36, Math.floor(options?.maxKeyframes ?? DEFAULT_MAX_KEYFRAMES)));

  const emit = (stage: WardrobeDigitizationStage, message: string, done: number, total: number, progress: number) => {
    if (signal?.aborted || isCurrent?.() === false) return;
    onProgress?.({ stage, message, done, total, progress: clamp01(progress) });
  };

  assertActive(signal, isCurrent);

  const alicevisionUrl = getConfiguredAliceVisionUrl();
  const useAliceVision = alicevisionUrl ? await checkAliceVisionHealthy(alicevisionUrl, signal) : false;
  assertActive(signal, isCurrent);

  emit('sampling', 'Sampling video frames across closet...', 0, maxKeyframes, 0.05);
  const sampledFrames = await readWardrobeVideoFrames(videoUri, signal, {
    maxFrames: Math.max(maxKeyframes, 24),
    maxDimension: 1024,
    ...(typeof options?.fallbackDurationMs === 'number' && options.fallbackDurationMs > 0
      ? { fallbackDurationMs: options.fallbackDurationMs }
      : {}),
    onFrameProgress: (done, total) => {
      emit('sampling', `Extracting frame ${done} of ${total}...`, done, total, 0.05 + 0.3 * (done / Math.max(1, total)));
    },
  });
  assertActive(signal, isCurrent);

  if (sampledFrames.length === 0) {
    throw new Error('No video frames could be extracted');
  }

  emit('filtering', 'Selecting sharpest distinct closet views...', 0, sampledFrames.length, 0.38);
  const keyframes = selectDistinctSharpKeyframes(sampledFrames, { maxKeyframes });
  assertActive(signal, isCurrent);
  emit('filtering', `Selected ${keyframes.length} sharp keyframes`, keyframes.length, sampledFrames.length, 0.45);

  if (useAliceVision) {
    emit('analyzing', 'Analyzing wardrobe video with AliceVision...', 0, keyframes.length, 0.5);
    try {
      const res = await fetchWithTimeout(
        `${alicevisionUrl}/digitize-frames`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            frames: keyframes.map(k => k.base64),
            timestampsMs: keyframes.map(k => k.timeMs),
            maxKeyframes,
          }),
        },
        ALICEVISION_DIGITIZE_TIMEOUT_MS,
        signal
      );
      assertActive(signal, isCurrent);
      if (res.ok) {
        const json = await res.json();
        const normalized = normalizeAliceVisionResult(
          json,
          sampledFrames.length,
          keyframes.length,
          keyframes[0].base64,
          startedAt
        );
        if (normalized) {
          emit('complete', `Digitized ${normalized.items.length} unique garments`, normalized.items.length, normalized.items.length, 1);
          return normalized;
        }
      }
    } catch (error: any) {
      if (error?.name === 'AbortError' && (signal?.aborted || isCurrent?.() === false)) {
        throw error;
      }
      // Fall back seamlessly to Edge AI pipeline when AliceVision errors or returns non-OK.
    }
  }

  assertActive(signal, isCurrent);
  emit('analyzing', `Detecting garments across ${keyframes.length} keyframes...`, 0, keyframes.length, 0.5);

  const framePayloads = keyframes.map(k => k.base64);
  const frameTimestamps = keyframes.map(k => k.timeMs);
  const batchResponse = onProgress
    ? await ExternalAIService.digitizeWardrobeFrames(
        framePayloads,
        frameTimestamps,
        signal,
        (done, total) => {
          emit(
            'analyzing',
            `Detecting garments (${done}/${total} keyframes)...`,
            done,
            total,
            0.5 + 0.32 * (done / Math.max(1, total))
          );
        }
      )
    : await ExternalAIService.digitizeWardrobeFrames(framePayloads, frameTimestamps, signal);
  assertActive(signal, isCurrent);

  emit('deduplicating', 'Tracking and deduplicating garments across frames...', 0, batchResponse.frames.length, 0.85);

  const frameDetections: FrameDetectionsInput[] = batchResponse.frames.map((frame, idx) => {
    const kf = keyframes[frame.frameIndex] ?? keyframes[idx];
    return {
      frameIndex: frame.frameIndex,
      timestampMs: frame.timestampMs ?? kf?.timeMs ?? idx * 1000,
      frameBase64: kf?.base64,
      frameSharpness: kf?.quality.sharpness,
      items: frame.items.map((item: DigitizedFrameItem) => ({
        ...item,
        detectionSources: ['nvidia_multigarment'],
      })),
    };
  });

  const deduplicated = deduplicateDetectedWardrobeItems(frameDetections);
  assertActive(signal, isCurrent);

  const finalItems = await applyLocalBboxCropsToUncroppedItems(deduplicated.items, signal);
  assertActive(signal, isCurrent);

  emit('complete', `Digitized ${finalItems.length} unique garments`, finalItems.length, finalItems.length, 1);

  return {
    items: finalItems,
    stats: {
      framesSampled: sampledFrames.length,
      keyframesAnalyzed: keyframes.length,
      rawDetections: deduplicated.rawDetections,
      duplicatesMerged: deduplicated.duplicatesMerged,
      source: 'edge-ai',
      processingTimeMs: Date.now() - startedAt,
    },
  };
}
