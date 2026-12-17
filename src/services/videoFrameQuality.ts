/**
 * Pure TypeScript JPEG / pixel quality analyzer and pan-aware keyframe selector.
 * Uses jpeg-js when available on valid JPEG payloads and falls back cleanly
 * to a deterministic pixel-grid synthesis for mocked/synthetic base64 inputs.
 */

export interface DecodedFramePixels {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  decodedFromJpeg: boolean;
}

export interface FrameQualityMetrics {
  /** 64-bit difference hash as 16-char lowercase hex string */
  dHash: string;
  /** 3x3 spatial average RGB signature (27 values normalized 0..1) */
  spatialRgb: number[];
  /** Edge-gradient sharpness score (>= 0, higher = sharper) */
  sharpness: number;
  /** Mean luma brightness (0..255) */
  brightness: number;
  /** Dominant color hex (#RRGGBB) */
  dominantColorHex: string;
  /** True when real JPEG pixels were decoded; false for synthetic fallback */
  decodedFromJpeg: boolean;
}

export interface KeyframeCandidateInput {
  timeMs: number;
  base64: string;
}

export interface SelectedKeyframe<T extends KeyframeCandidateInput = KeyframeCandidateInput> {
  timeMs: number;
  base64: string;
  frameIndex: number;
  clusterId: number;
  quality: FrameQualityMetrics;
  original: T;
}

export interface SelectKeyframesOptions {
  maxKeyframes?: number;
  duplicateHammingThreshold?: number;
}

interface JpegJsModule {
  decode: (
    jpegData: Uint8Array,
    opts?: {
      useTArray?: boolean;
      formatAsRGBA?: boolean;
      tolerantDecoding?: boolean;
      maxResolutionInMP?: number;
      maxMemoryUsageInMB?: number;
    }
  ) => { width: number; height: number; data: Uint8Array };
}

const DEFAULT_MAX_KEYFRAMES = 16;
const DEFAULT_DUPLICATE_HAMMING_THRESHOLD = 6;
const MAX_SPATIAL_DIST_FOR_DUPLICATE = 0.35;

const BASE64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const BASE64_LOOKUP = (() => {
  const table = new Int16Array(256).fill(-1);
  for (let i = 0; i < BASE64_ALPHABET.length; i++) {
    table[BASE64_ALPHABET.charCodeAt(i)] = i;
  }
  return table;
})();

let cachedJpegJs: JpegJsModule | null | undefined;

function getJpegJs(): JpegJsModule | null {
  if (cachedJpegJs !== undefined) return cachedJpegJs;
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require('jpeg-js') as JpegJsModule;
    cachedJpegJs = mod && typeof mod.decode === 'function' ? mod : null;
  } catch {
    cachedJpegJs = null;
  }
  return cachedJpegJs;
}

function stripDataUrlPrefix(value: string): string {
  const trimmed = value.trim();
  if (!trimmed.startsWith('data:')) return trimmed;
  const commaIndex = trimmed.indexOf(',');
  return commaIndex >= 0 ? trimmed.slice(commaIndex + 1).trim() : trimmed;
}

/** Decode base64 (or raw synthetic text fallback) into deterministic bytes without Node Buffer. */
export function decodeBase64ToBytes(base64OrDataUrl: string): { bytes: Uint8Array; isValidBase64: boolean } {
  const raw = stripDataUrlPrefix(base64OrDataUrl);
  const cleaned = raw.replace(/\s+/g, '');

  if (cleaned.length >= 4 && cleaned.length % 4 === 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(cleaned)) {
    const padding = cleaned.endsWith('==') ? 2 : cleaned.endsWith('=') ? 1 : 0;
    const outputLength = (cleaned.length / 4) * 3 - padding;
    const bytes = new Uint8Array(Math.max(0, outputLength));
    let outIdx = 0;

    for (let i = 0; i < cleaned.length; i += 4) {
      const a = BASE64_LOOKUP[cleaned.charCodeAt(i)] ?? 0;
      const b = BASE64_LOOKUP[cleaned.charCodeAt(i + 1)] ?? 0;
      const cVal = cleaned[i + 2] === '=' ? 0 : (BASE64_LOOKUP[cleaned.charCodeAt(i + 2)] ?? 0);
      const dVal = cleaned[i + 3] === '=' ? 0 : (BASE64_LOOKUP[cleaned.charCodeAt(i + 3)] ?? 0);
      const triple = (a << 18) | (b << 12) | (cVal << 6) | dVal;

      if (outIdx < outputLength) bytes[outIdx++] = (triple >> 16) & 0xff;
      if (outIdx < outputLength) bytes[outIdx++] = (triple >> 8) & 0xff;
      if (outIdx < outputLength) bytes[outIdx++] = triple & 0xff;
    }
    return { bytes, isValidBase64: true };
  }

  // Deterministic UTF-8-like byte fallback for synthetic test strings (e.g. "frame-1").
  const fallback = new Uint8Array(Math.max(1, raw.length));
  for (let i = 0; i < raw.length; i++) {
    fallback[i] = raw.charCodeAt(i) & 0xff;
  }
  return { bytes: fallback, isValidBase64: false };
}

function synthesizeFallbackPixels(bytes: Uint8Array, rawKey: string): DecodedFramePixels {
  const width = 16;
  const height = 16;
  const rgba = new Uint8ClampedArray(width * height * 4);

  // Mix full string bytes via FNV-1a so short synthetic strings differ cleanly.
  let seed = 2166136261;
  for (let i = 0; i < rawKey.length; i++) {
    seed ^= rawKey.charCodeAt(i) & 0xff;
    seed = Math.imul(seed, 16777619) >>> 0;
  }
  for (let i = 0; i < Math.min(bytes.length, 256); i++) {
    seed ^= bytes[i];
    seed = Math.imul(seed, 16777619) >>> 0;
  }

  let state = seed || 0x9e3779b9;
  for (let i = 0; i < width * height; i++) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    state >>>= 0;
    const base = bytes.length > 0 ? bytes[i % bytes.length] : 128;
    const offset = i * 4;
    rgba[offset] = (base + (state & 0xff)) & 0xff;
    rgba[offset + 1] = (base + ((state >>> 8) & 0xff)) & 0xff;
    rgba[offset + 2] = (base + ((state >>> 16) & 0xff)) & 0xff;
    rgba[offset + 3] = 255;
  }

  return { width, height, rgba, decodedFromJpeg: false };
}

/** Decode a JPEG payload (via jpeg-js when valid JPEG) or synthesize deterministic pixels for mocks. */
export function decodeFramePixels(base64OrDataUrl: string): DecodedFramePixels {
  const safeInput = typeof base64OrDataUrl === 'string' ? base64OrDataUrl : '';
  const { bytes } = decodeBase64ToBytes(safeInput);

  const looksLikeJpeg = bytes.length >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8;
  if (looksLikeJpeg) {
    const jpegJs = getJpegJs();
    if (jpegJs) {
      try {
        const decoded = jpegJs.decode(bytes, {
          useTArray: true,
          formatAsRGBA: true,
          tolerantDecoding: true,
          maxResolutionInMP: 25,
          maxMemoryUsageInMB: 128,
        });
        if (decoded && decoded.width > 0 && decoded.height > 0 && decoded.data?.length >= decoded.width * decoded.height * 4) {
          return {
            width: decoded.width,
            height: decoded.height,
            rgba: new Uint8ClampedArray(decoded.data.buffer, decoded.data.byteOffset, decoded.width * decoded.height * 4),
            decodedFromJpeg: true,
          };
        }
      } catch {
        // Malformed JPEG bytes fall through to deterministic synthesis.
      }
    }
  }

  return synthesizeFallbackPixels(bytes, safeInput);
}

export function rgbToHex(r: number, g: number, b: number): string {
  const clampByte = (value: number) => Math.max(0, Math.min(255, Math.round(value)));
  const hex = (value: number) => clampByte(value).toString(16).padStart(2, '0').toUpperCase();
  return `#${hex(r)}${hex(g)}${hex(b)}`;
}

export function hexToRgb(hex: string): [number, number, number] | null {
  const match = /^#?([0-9a-f]{6})$/i.exec((hex || '').trim());
  if (!match) return null;
  const int = parseInt(match[1], 16);
  return [(int >> 16) & 0xff, (int >> 8) & 0xff, int & 0xff];
}

export function colorHexDistance(hexA: string, hexB: string): number {
  const rgbA = hexToRgb(hexA);
  const rgbB = hexToRgb(hexB);
  if (!rgbA || !rgbB) return 442;
  const dr = rgbA[0] - rgbB[0];
  const dg = rgbA[1] - rgbB[1];
  const db = rgbA[2] - rgbB[2];
  return Math.sqrt(dr * dr + dg * dg + db * db);
}

/** Compute 64-bit difference hash (16-char lowercase hex) over an area-averaged 9x8 luma grid. */
export function computeDHash(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): string {
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return '0000000000000000';
  }

  const cols = 9;
  const rows = 8;
  const grid = new Float64Array(cols * rows);
  const strideX = Math.max(1, Math.floor(width / 180));
  const strideY = Math.max(1, Math.floor(height / 160));

  for (let gy = 0; gy < rows; gy++) {
    const yStart = Math.floor((gy * height) / rows);
    const yEnd = Math.max(yStart + 1, Math.floor(((gy + 1) * height) / rows));
    for (let gx = 0; gx < cols; gx++) {
      const xStart = Math.floor((gx * width) / cols);
      const xEnd = Math.max(xStart + 1, Math.floor(((gx + 1) * width) / cols));

      let sum = 0;
      let count = 0;
      for (let y = yStart; y < yEnd; y += strideY) {
        const rowOffset = y * width;
        for (let x = xStart; x < xEnd; x += strideX) {
          const idx = (rowOffset + x) * 4;
          if (rgba[idx + 3] < 128) continue;
          const luma = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
          sum += luma;
          count++;
        }
      }
      grid[gy * cols + gx] = count > 0 ? sum / count : 0;
    }
  }

  let hex = '';
  let nibble = 0;
  let bitPos = 3;
  for (let gy = 0; gy < rows; gy++) {
    for (let gx = 0; gx < 8; gx++) {
      const bit = grid[gy * cols + gx] < grid[gy * cols + gx + 1] ? 1 : 0;
      nibble |= bit << bitPos;
      if (bitPos === 0) {
        hex += nibble.toString(16);
        nibble = 0;
        bitPos = 3;
      } else {
        bitPos--;
      }
    }
  }

  return hex;
}

const POPCOUNT_4BIT = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/** Hamming distance (0..64) between two 16-char hex dHashes. */
export function dHashHammingDistance(hashA: string, hashB: string): number {
  const a = (hashA || '').trim().toLowerCase();
  const b = (hashB || '').trim().toLowerCase();
  if (a.length !== 16 || b.length !== 16) return 64;
  let distance = 0;
  for (let i = 0; i < 16; i++) {
    const va = parseInt(a[i], 16);
    const vb = parseInt(b[i], 16);
    if (Number.isNaN(va) || Number.isNaN(vb)) return 64;
    distance += POPCOUNT_4BIT[va ^ vb];
  }
  return distance;
}

/** Compute normalized 3x3 spatial RGB signature (27 values in 0..1). */
export function computeSpatialRgb(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): number[] {
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return new Array(27).fill(0);
  }
  const strideX = Math.max(1, Math.floor(width / 150));
  const strideY = Math.max(1, Math.floor(height / 150));
  const signature: number[] = [];

  for (let gy = 0; gy < 3; gy++) {
    const yStart = Math.floor((gy * height) / 3);
    const yEnd = Math.max(yStart + 1, Math.floor(((gy + 1) * height) / 3));
    for (let gx = 0; gx < 3; gx++) {
      const xStart = Math.floor((gx * width) / 3);
      const xEnd = Math.max(xStart + 1, Math.floor(((gx + 1) * width) / 3));

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let count = 0;
      for (let y = yStart; y < yEnd; y += strideY) {
        const rowOffset = y * width;
        for (let x = xStart; x < xEnd; x += strideX) {
          const idx = (rowOffset + x) * 4;
          if (rgba[idx + 3] < 128) continue;
          sumR += rgba[idx];
          sumG += rgba[idx + 1];
          sumB += rgba[idx + 2];
          count++;
        }
      }
      if (count > 0) {
        signature.push(sumR / (count * 255), sumG / (count * 255), sumB / (count * 255));
      } else {
        signature.push(0, 0, 0);
      }
    }
  }
  return signature;
}

/** Mean absolute channel distance (0..1) between two 3x3 spatial RGB signatures. */
export function spatialRgbDistance(sigA: readonly number[], sigB: readonly number[]): number {
  if (sigA.length === 0 || sigA.length !== sigB.length) return 1;
  let total = 0;
  for (let i = 0; i < sigA.length; i++) {
    total += Math.abs(sigA[i] - sigB[i]);
  }
  return total / sigA.length;
}

function computeSharpnessAndBrightness(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number
): { sharpness: number; brightness: number } {
  if (width < 3 || height < 3 || rgba.length < width * height * 4) {
    return { sharpness: 0, brightness: 0 };
  }

  const maxSide = 96;
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const w = Math.max(3, Math.round(width * scale));
  const h = Math.max(3, Math.round(height * scale));
  const lumaGrid = new Float64Array(w * h);

  let lumaSum = 0;
  let lumaCount = 0;

  for (let y = 0; y < h; y++) {
    const srcY = Math.min(height - 1, Math.floor((y * height) / h));
    for (let x = 0; x < w; x++) {
      const srcX = Math.min(width - 1, Math.floor((x * width) / w));
      const idx = (srcY * width + srcX) * 4;
      const luma = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
      lumaGrid[y * w + x] = luma;
      if (rgba[idx + 3] >= 128) {
        lumaSum += luma;
        lumaCount++;
      }
    }
  }

  // Sobel Tenengrad gradient energy measures edge crispness vs motion/defocus blur.
  let gradEnergySum = 0;
  let gradCount = 0;
  for (let y = 1; y < h - 1; y++) {
    const rPrev = (y - 1) * w;
    const rCurr = y * w;
    const rNext = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const tl = lumaGrid[rPrev + x - 1];
      const tc = lumaGrid[rPrev + x];
      const tr = lumaGrid[rPrev + x + 1];
      const ml = lumaGrid[rCurr + x - 1];
      const mr = lumaGrid[rCurr + x + 1];
      const bl = lumaGrid[rNext + x - 1];
      const bc = lumaGrid[rNext + x];
      const br = lumaGrid[rNext + x + 1];

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      gradEnergySum += gx * gx + gy * gy;
      gradCount++;
    }
  }

  const sharpness = gradCount > 0 ? Math.round((gradEnergySum / gradCount / 16) * 100) / 100 : 0;
  const brightness = lumaCount > 0 ? Math.round((lumaSum / lumaCount) * 100) / 100 : 0;
  return { sharpness, brightness };
}

function computeDominantColorHex(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number): string {
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return '#808080';
  }

  const strideX = Math.max(1, Math.floor(width / 80));
  const strideY = Math.max(1, Math.floor(height / 80));

  // Estimate outer border background color so solid studio/closet walls do not drown out patterned garments.
  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCount = 0;
  const borderX = Math.max(1, Math.floor(width * 0.08));
  const borderY = Math.max(1, Math.floor(height * 0.08));

  for (let y = 0; y < height; y += strideY) {
    for (let x = 0; x < width; x += strideX) {
      if (x >= borderX && x < width - borderX && y >= borderY && y < height - borderY) continue;
      const idx = (y * width + x) * 4;
      if (rgba[idx + 3] < 128) continue;
      bgR += rgba[idx];
      bgG += rgba[idx + 1];
      bgB += rgba[idx + 2];
      bgCount++;
    }
  }
  const hasBg = bgCount > 0;
  const meanBgR = hasBg ? bgR / bgCount : 240;
  const meanBgG = hasBg ? bgG / bgCount : 240;
  const meanBgB = hasBg ? bgB / bgCount : 240;

  // 8x8x8 RGB quantized bins (step 32) keep textured/compressed garment shades in one cluster.
  const allBins = new Map<number, { weight: number; sumR: number; sumG: number; sumB: number }>();
  const fgBins = new Map<number, { weight: number; sumR: number; sumG: number; sumB: number }>();
  let centerTotalWeight = 0;
  let centerFgWeight = 0;

  const xMinCenter = width * 0.2;
  const xMaxCenter = width * 0.8;
  const yMinCenter = height * 0.2;
  const yMaxCenter = height * 0.8;

  for (let y = 0; y < height; y += strideY) {
    const inCenterY = y >= yMinCenter && y <= yMaxCenter;
    for (let x = 0; x < width; x += strideX) {
      const idx = (y * width + x) * 4;
      if (rgba[idx + 3] < 128) continue;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      const inCenter = inCenterY && x >= xMinCenter && x <= xMaxCenter;
      const w = inCenter ? 4 : 1;
      const key = ((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5);

      const allEntry = allBins.get(key);
      if (allEntry) {
        allEntry.weight += w;
        allEntry.sumR += r * w;
        allEntry.sumG += g * w;
        allEntry.sumB += b * w;
      } else {
        allBins.set(key, { weight: w, sumR: r * w, sumG: g * w, sumB: b * w });
      }

      if (inCenter) centerTotalWeight += w;

      const bgDist = Math.hypot(r - meanBgR, g - meanBgG, b - meanBgB);
      if (hasBg && bgDist > 36) {
        if (inCenter) centerFgWeight += w;
        const fgEntry = fgBins.get(key);
        if (fgEntry) {
          fgEntry.weight += w;
          fgEntry.sumR += r * w;
          fgEntry.sumG += g * w;
          fgEntry.sumB += b * w;
        } else {
          fgBins.set(key, { weight: w, sumR: r * w, sumG: g * w, sumB: b * w });
        }
      }
    }
  }

  const useFgBins = centerTotalWeight > 0 && centerFgWeight / centerTotalWeight >= 0.2 && fgBins.size > 0;
  const targetBins = useFgBins ? fgBins : allBins;

  let best: { weight: number; sumR: number; sumG: number; sumB: number } | undefined;
  for (const entry of targetBins.values()) {
    if (!best || entry.weight > best.weight) best = entry;
  }

  if (!best || best.weight <= 0) return '#808080';
  return rgbToHex(best.sumR / best.weight, best.sumG / best.weight, best.sumB / best.weight);
}

/** Analyze a single video frame or crop JPEG (or synthetic mock string). */
export function analyzeFrameQuality(base64OrDataUrl: string): FrameQualityMetrics {
  const decoded = decodeFramePixels(base64OrDataUrl);
  const dHash = computeDHash(decoded.rgba, decoded.width, decoded.height);
  const spatialRgb = computeSpatialRgb(decoded.rgba, decoded.width, decoded.height);
  const { sharpness, brightness } = decoded.decodedFromJpeg
    ? computeSharpnessAndBrightness(decoded.rgba, decoded.width, decoded.height)
    : { sharpness: 0, brightness: 128 };
  const dominantColorHex = computeDominantColorHex(decoded.rgba, decoded.width, decoded.height);

  return {
    dHash,
    spatialRgb,
    sharpness,
    brightness,
    dominantColorHex,
    decodedFromJpeg: decoded.decodedFromJpeg,
  };
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Cluster consecutive stationary frames, drop blurry whip-pan frames when sharper
 * neighbors exist, and preserve full timeline coverage up to maxKeyframes (default 16).
 */
export function selectDistinctSharpKeyframes<T extends KeyframeCandidateInput>(
  frames: readonly T[],
  options?: SelectKeyframesOptions
): Array<SelectedKeyframe<T>> {
  if (frames.length === 0) return [];

  const maxKeyframes = Math.max(
    1,
    Number.isFinite(options?.maxKeyframes) ? Math.floor(options!.maxKeyframes!) : DEFAULT_MAX_KEYFRAMES
  );
  const duplicateHammingThreshold =
    Number.isFinite(options?.duplicateHammingThreshold) && (options?.duplicateHammingThreshold ?? -1) >= 0
      ? options!.duplicateHammingThreshold!
      : DEFAULT_DUPLICATE_HAMMING_THRESHOLD;

  const analyzed = frames.map((original, frameIndex) => ({
    original,
    frameIndex,
    timeMs: original.timeMs,
    base64: original.base64,
    quality: analyzeFrameQuality(original.base64),
  }));

  if (analyzed.length === 1) {
    return [{ ...analyzed[0], clusterId: 0 }];
  }

  // Drop motion-blurred whip-pan frames when markedly sharper local neighbors exist.
  const positiveSharpness = analyzed.map(f => f.quality.sharpness).filter(s => s > 0);
  const medianSharpness = median(positiveSharpness);

  let sharpCandidates = analyzed.filter((frame, index) => {
    if (analyzed.length < 3 || medianSharpness <= 0) return true;
    let maxNeighbor = 0;
    for (let offset = -2; offset <= 2; offset++) {
      if (offset === 0) continue;
      const neighborIdx = index + offset;
      if (neighborIdx >= 0 && neighborIdx < analyzed.length) {
        maxNeighbor = Math.max(maxNeighbor, analyzed[neighborIdx].quality.sharpness);
      }
    }
    if (maxNeighbor <= 0) return true;
    const isBlurryWhipPan =
      frame.quality.sharpness < maxNeighbor * 0.42 && frame.quality.sharpness < medianSharpness * 0.7;
    return !isBlurryWhipPan;
  });

  if (sharpCandidates.length === 0) {
    sharpCandidates = analyzed;
  }

  // Cluster consecutive stationary frames and pick the sharpest frame per cluster.
  const clusters: Array<typeof sharpCandidates> = [];
  for (const candidate of sharpCandidates) {
    const currentCluster = clusters[clusters.length - 1];
    if (!currentCluster) {
      clusters.push([candidate]);
      continue;
    }
    const anchor = currentCluster[0];
    const hamming = dHashHammingDistance(candidate.quality.dHash, anchor.quality.dHash);
    const spatialDist = spatialRgbDistance(candidate.quality.spatialRgb, anchor.quality.spatialRgb);
    if (hamming <= duplicateHammingThreshold && spatialDist <= MAX_SPATIAL_DIST_FOR_DUPLICATE) {
      currentCluster.push(candidate);
    } else {
      clusters.push([candidate]);
    }
  }

  const representatives: Array<SelectedKeyframe<T>> = clusters.map((cluster, clusterId) => {
    let best = cluster[0];
    for (let i = 1; i < cluster.length; i++) {
      if (cluster[i].quality.sharpness > best.quality.sharpness) {
        best = cluster[i];
      }
    }
    return { ...best, clusterId };
  });

  if (representatives.length <= maxKeyframes) {
    return representatives;
  }

  if (maxKeyframes === 1) {
    let sharpest = representatives[0];
    for (const rep of representatives) {
      if (rep.quality.sharpness > sharpest.quality.sharpness) sharpest = rep;
    }
    return [sharpest];
  }

  // Preserve first & last keyframes and sample sharpest representatives across interior timeline buckets.
  const selected: Array<SelectedKeyframe<T>> = [representatives[0]];
  const interior = representatives.slice(1, representatives.length - 1);
  const interiorSlots = maxKeyframes - 2;

  for (let slot = 0; slot < interiorSlots; slot++) {
    const start = Math.floor((slot * interior.length) / interiorSlots);
    const end = Math.max(start + 1, Math.floor(((slot + 1) * interior.length) / interiorSlots));
    let best = interior[start];
    for (let idx = start + 1; idx < end && idx < interior.length; idx++) {
      if (interior[idx].quality.sharpness > best.quality.sharpness) {
        best = interior[idx];
      }
    }
    if (best) selected.push(best);
  }

  selected.push(representatives[representatives.length - 1]);
  return selected.sort((a, b) => a.frameIndex - b.frameIndex);
}
