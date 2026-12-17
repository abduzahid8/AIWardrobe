import type { ImageSourcePropType } from 'react-native';
import { usableProductImageUri } from '../components/ProductImageFallback';

export type ThinkingEngine = 'stylist5' | 'stylist6' | 'stylist6cloud';
export type ThinkingProcessIndex = 0 | 1 | 2;
export type ThinkingProcessId = 'compose' | 'critique' | 'curate';

export interface ProcessPalette {
  id: ThinkingProcessId;
  accent: string;
  secondary: string;
  softBg: string;
  softBorder: string;
  sealBg: string;
}

export const THINKING_PROCESS_IDS: readonly [ThinkingProcessId, ThinkingProcessId, ThinkingProcessId] = [
  'compose',
  'critique',
  'curate',
];

export const PROCESS_PALETTES: readonly [ProcessPalette, ProcessPalette, ProcessPalette] = [
  {
    id: 'compose',
    accent: '#2B5CE9',
    secondary: '#4F7DF3',
    softBg: 'rgba(43, 92, 233, 0.11)',
    softBorder: 'rgba(43, 92, 233, 0.26)',
    sealBg: '#2B5CE9',
  },
  {
    id: 'critique',
    accent: '#5B4CE9',
    secondary: '#7C6FF2',
    softBg: 'rgba(91, 76, 233, 0.11)',
    softBorder: 'rgba(91, 76, 233, 0.28)',
    sealBg: '#5B4CE9',
  },
  {
    id: 'curate',
    accent: '#0F8A5F',
    secondary: '#0A1931',
    softBg: 'rgba(15, 138, 95, 0.12)',
    softBorder: 'rgba(15, 138, 95, 0.30)',
    sealBg: '#0A1931',
  },
];

export interface AIThinkingClothingItem {
  id: string;
  image: string;
  name?: string;
  type?: string;
  category?: string;
  macroCategory?: string;
  isAnchor?: boolean;
}

export interface PreparedOrbitGarment {
  slotKey: string;
  id: string;
  image: string;
  localFallback?: ImageSourcePropType;
  name?: string;
  macroSlot: 'top' | 'outerwear' | 'bottom' | 'shoes' | 'other';
  isAnchor: boolean;
  angleDeg: number;
  centerX: number;
  centerY: number;
  left: number;
  top: number;
  floatPhase: number;
}

export interface OrbitStageLayout {
  centerX: number;
  centerY: number;
  orbitRadius: number;
  coreSize: number;
  thumbWidth: number;
  thumbHeight: number;
}

export interface DualOrbitStageLayout extends OrbitStageLayout {
  isDualRing: boolean;
  innerCount: number;
  outerCount: number;
  outerRadiusX: number;
  outerRadiusY: number;
  outerThumbWidth: number;
  outerThumbHeight: number;
  coreToInnerGap: number;
  innerToOuterGap: number;
}

export interface OrbitBatchResult {
  innerGarments: PreparedOrbitGarment[];
  outerGarments: PreparedOrbitGarment[];
  upcomingUris: string[];
  totalPoolCount: number;
  batchNumber: number;
  hasMultipleBatches: boolean;
}

/**
 * Lightweight single-garment bundled illustrations used ONLY when no usable remote
 * wardrobe or shop photos are supplied — guarantees zero blank white cards
 * and avoids multi-megabyte full-outfit fallbacks.
 */
export const BUNDLED_FALLBACK_GARMENTS: Array<{
  id: string;
  asset: ImageSourcePropType;
  macroSlot: PreparedOrbitGarment['macroSlot'];
}> = [
  { id: 'fallback-top', asset: require('../../assets/images/basic_white_tshirt.png'), macroSlot: 'top' },
  { id: 'fallback-layer', asset: require('../../assets/images/basic_cardigan.png'), macroSlot: 'outerwear' },
  { id: 'fallback-bottom', asset: require('../../assets/images/basic_brown_pants.png'), macroSlot: 'bottom' },
  { id: 'fallback-shoes', asset: require('../../assets/images/basic_brown_loafers.png'), macroSlot: 'shoes' },
  { id: 'fallback-polo', asset: require('../../assets/images/basic_polo_navy.png'), macroSlot: 'top' },
  { id: 'fallback-hoodie', asset: require('../../assets/images/basic_zip_hoodie.png'), macroSlot: 'outerwear' },
];

/** Honest 3-process transition schedules aligned with real Stylist 6 (25-59s) and Stylist 5 (6-15s) latency. */
export const STYLIST6_PROCESS_DELAYS_MS = [10000, 14000] as const;
export const STYLIST5_PROCESS_DELAYS_MS = [3500, 4000] as const;
export const THINKING_TOTAL_PROCESS_COUNT = 3;
export const PAIRING_TICK_MS = 2200;
export const ORBIT_BATCH_CYCLE_MS = 2400;
export const MICRO_THOUGHT_TICK_MS = 2800;
export const STILL_REFINING_DELAY_S6_MS = 34000;
export const STILL_REFINING_DELAY_S5_MS = 12000;
export const DUAL_RING_MIN_STAGE_HEIGHT = 240;
export const DUAL_RING_MIN_STAGE_WIDTH = 260;
export const INNER_RING_COUNT = 6;
export const OUTER_RING_OPACITIES: readonly [number, number, number] = [0.62, 0.22, 0.10];

export interface ProcessPacingConfig {
  delaysMs: readonly [number, number];
  stillRefiningDelayMs: number;
}

export function resolveProcessPacing(engine?: ThinkingEngine): ProcessPacingConfig {
  if (engine === 'stylist5') {
    return {
      delaysMs: STYLIST5_PROCESS_DELAYS_MS,
      stillRefiningDelayMs: STILL_REFINING_DELAY_S5_MS,
    };
  }
  return {
    delaysMs: STYLIST6_PROCESS_DELAYS_MS,
    stillRefiningDelayMs: STILL_REFINING_DELAY_S6_MS,
  };
}

/** Visual photo critique is active ONLY on Stylist 6 when NVIDIA/VLM visual review is enabled. */
export function isVisualCritiqueActive(
  engine?: ThinkingEngine,
  nvidiaVisual?: boolean,
): boolean {
  return engine !== 'stylist5' && nvidiaVisual === true;
}

export type LookBadgeStatus = 'draft' | 'active_compose' | 'auditing' | 'verified' | 'polish' | 'curated';

export interface LookBadgeItem {
  index: 0 | 1 | 2;
  code: '01' | '02' | '03';
  status: LookBadgeStatus;
}

/** Computes live Look 01 / 02 / 03 status badges across the 3 AI processes. */
export function resolvePortfolioLookBadges(
  processIndex: ThinkingProcessIndex,
  tick: number,
  allowSurgicalPolish = true,
): [LookBadgeItem, LookBadgeItem, LookBadgeItem] {
  const safeTick = Math.max(0, Math.floor(tick));
  const activeLook = safeTick % 3;
  const codes: readonly ['01', '02', '03'] = ['01', '02', '03'];

  return codes.map((code, idx) => {
    const i = idx as 0 | 1 | 2;
    if (processIndex === 0) {
      return {
        index: i,
        code,
        status: i === activeLook ? 'active_compose' : 'draft',
      };
    }
    if (processIndex === 1) {
      return {
        index: i,
        code,
        status: i === activeLook ? 'auditing' : i < activeLook ? 'verified' : 'draft',
      };
    }
    // Process 3: rotate surgical slot polish across Looks 02/03 (when supported) while keeping curated seals visible.
    const polishLook = safeTick % 2 === 0 ? 1 : 2;
    if (allowSurgicalPolish && i === polishLook && safeTick % 3 !== 2) {
      return { index: i, code, status: 'polish' };
    }
    return { index: i, code, status: 'curated' };
  }) as [LookBadgeItem, LookBadgeItem, LookBadgeItem];
}

/** Normalizes a clothing item's category/type to one of the 4 outfit slots. */
export function resolveGarmentMacroSlot(
  item: Pick<AIThinkingClothingItem, 'macroCategory' | 'category' | 'type' | 'name'>,
): PreparedOrbitGarment['macroSlot'] {
  const macro = String(item.macroCategory || '').trim().toLowerCase();
  if (macro === 'top' || macro === 'outerwear' || macro === 'bottom' || macro === 'shoes') {
    return macro;
  }
  const combined = `${item.type || ''} ${item.category || ''} ${item.name || ''}`.toLowerCase();
  if (/\b(shoe|sneaker|boot|loafer|sandal|derby|derbies|footwear|trainer|heel|mule)\b/.test(combined)) {
    return 'shoes';
  }
  if (/\b(pant|trouser|jean|chino|short|skirt|bottom|lower[_\s-]?body)\b/.test(combined)) {
    return 'bottom';
  }
  if (/\b(jacket|coat|blazer|cardigan|sweater|knit|hoodie|vest|bomber|trench|outerwear)\b/.test(combined)) {
    return 'outerwear';
  }
  if (/\b(shirt|tee|t-shirt|polo|blouse|top|upper[_\s-]?body)\b/.test(combined)) {
    return 'top';
  }
  return 'other';
}

/** Picks an Ionicons glyph for a garment slot fallback (when an image fails to load). */
export function garmentSlotIcon(slot: PreparedOrbitGarment['macroSlot']): string {
  switch (slot) {
    case 'shoes':
      return 'footsteps-outline';
    case 'outerwear':
      return 'layers-outline';
    case 'bottom':
      return 'cut-outline';
    case 'top':
      return 'shirt-outline';
    default:
      return 'pricetag-outline';
  }
}

/** Formats verified loaded or catalog-wide garment pool size for the stage funnel pill. */
export function formatPoolCountLabel(poolCount: number, poolHasMore = false): string {
  const safe = Math.max(0, Math.floor(Number.isFinite(poolCount) ? poolCount : 0));
  let formatted = String(safe);
  try {
    formatted = safe.toLocaleString('en-US');
  } catch {
    formatted = String(safe);
  }
  return poolHasMore ? `${formatted}+` : formatted;
}

/**
 * Computes spacious, non-overlapping orbit geometry inside the measured hero stage.
 * Adapts cleanly to compact viewports (<220px stage height) without clipping or touching
 * the central core, while preserving >=16px clearance on standard phone/tablet dimensions.
 */
export function computeOrbitLayout(stageWidth: number, stageHeight: number): OrbitStageLayout {
  const safeW = Math.max(180, Number.isFinite(stageWidth) ? stageWidth : 360);
  const safeH = Math.max(130, Number.isFinite(stageHeight) ? stageHeight : 340);
  const minDim = Math.min(safeW, safeH);

  const thumbWidth = Math.max(32, Math.min(58, Math.round(minDim * 0.148)));
  const thumbHeight = Math.round(thumbWidth * 1.18);

  const maxRadiusX = safeW / 2 - thumbWidth / 2 - 12;
  const maxRadiusY = safeH / 2 - thumbHeight / 2 - 8;
  const orbitRadius = Math.max(38, Math.min(maxRadiusX, maxRadiusY, 150));

  const thumbHalfDiag = Math.hypot(thumbWidth / 2, thumbHeight / 2);
  const desiredClearance = minDim < 220 ? 8 : 18;
  const maxCoreSize = Math.max(38, Math.floor((orbitRadius - thumbHalfDiag - desiredClearance) * 2));
  const minCore = minDim < 220 ? 38 : 64;
  const coreSize = Math.max(minCore, Math.min(104, Math.round(orbitRadius * 0.68), maxCoreSize));

  return {
    centerX: safeW / 2,
    centerY: safeH / 2,
    orbitRadius,
    coreSize,
    thumbWidth,
    thumbHeight,
  };
}

/**
 * Computes two-tier discovery geometry: an Inner Active Showroom Ring (6 tiles wired to core)
 * plus an Outer Elliptical Discovery Ring (8-10 smaller perimeter tiles) when stageH >= 240.
 * Gracefully falls back to single-ring layout on compact <240px stages while strictly enforcing
 * zero core-to-inner overlap, zero inner-to-outer overlap, and zero edge clipping.
 */
export function computeDualOrbitLayout(stageWidth: number, stageHeight: number): DualOrbitStageLayout {
  const safeW = Math.max(180, Number.isFinite(stageWidth) ? stageWidth : 360);
  const safeH = Math.max(130, Number.isFinite(stageHeight) ? stageHeight : 340);
  const single = computeOrbitLayout(safeW, safeH);
  const singleHalfDiag = Math.hypot(single.thumbWidth / 2, single.thumbHeight / 2);
  const singleCoreGap = single.orbitRadius - singleHalfDiag - single.coreSize / 2;

  const fallbackSingle = (): DualOrbitStageLayout => ({
    ...single,
    isDualRing: false,
    innerCount: INNER_RING_COUNT,
    outerCount: 0,
    outerRadiusX: 0,
    outerRadiusY: 0,
    outerThumbWidth: 0,
    outerThumbHeight: 0,
    coreToInnerGap: singleCoreGap,
    innerToOuterGap: 0,
  });

  if (safeH < DUAL_RING_MIN_STAGE_HEIGHT || safeW < DUAL_RING_MIN_STAGE_WIDTH) {
    return fallbackSingle();
  }

  const halfW = safeW / 2;
  const halfH = safeH / 2;
  const minDim = Math.min(safeW, safeH);
  const edgePadX = 8;
  const edgePadY = 6;

  const thumbWidth = Math.max(30, Math.min(50, Math.round(minDim * 0.116)));
  const thumbHeight = Math.round(thumbWidth * 1.18);
  const innerHalfDiag = Math.hypot(thumbWidth / 2, thumbHeight / 2);

  const outerThumbWidth = Math.max(24, Math.min(40, Math.round(thumbWidth * 0.78)));
  const outerThumbHeight = Math.round(outerThumbWidth * 1.18);
  const outerHalfDiag = Math.hypot(outerThumbWidth / 2, outerThumbHeight / 2);

  const outerRadiusX = Math.min(halfW - outerThumbWidth / 2 - edgePadX, 270);
  const outerRadiusY = Math.min(halfH - outerThumbHeight / 2 - edgePadY, 210);
  const minOuterAxis = Math.min(outerRadiusX, outerRadiusY);

  const minRingGap = minDim < 280 ? 4 : 8;
  const minCoreGap = minDim < 280 ? 6 : 12;

  const maxInnerRadius = Math.floor(minOuterAxis - outerHalfDiag - innerHalfDiag - minRingGap);
  const maxCoreSize = Math.floor((maxInnerRadius - innerHalfDiag - minCoreGap) * 2);

  if (maxInnerRadius < 42 || maxCoreSize < 38) {
    return fallbackSingle();
  }

  const desiredCoreSize = Math.max(44, Math.min(86, Math.round(minDim * 0.195)));
  const coreSize = Math.max(38, Math.min(desiredCoreSize, maxCoreSize));
  const minInnerRadius = Math.ceil(coreSize / 2 + innerHalfDiag + minCoreGap);
  if (minInnerRadius > maxInnerRadius) {
    return fallbackSingle();
  }

  const orbitRadius = Math.min(
    maxInnerRadius,
    Math.max(minInnerRadius, Math.round((minInnerRadius + maxInnerRadius) / 2)),
  );
  const coreToInnerGap = orbitRadius - innerHalfDiag - coreSize / 2;
  const innerToOuterGap = minOuterAxis - outerHalfDiag - (orbitRadius + innerHalfDiag);

  if (coreToInnerGap <= 0 || innerToOuterGap <= 0) {
    return fallbackSingle();
  }

  const outerCount = safeH >= 300 && safeW >= 340 ? 10 : 8;

  return {
    centerX: halfW,
    centerY: halfH,
    orbitRadius,
    coreSize,
    thumbWidth,
    thumbHeight,
    isDualRing: true,
    innerCount: INNER_RING_COUNT,
    outerCount,
    outerRadiusX,
    outerRadiusY,
    outerThumbWidth,
    outerThumbHeight,
    coreToInnerGap,
    innerToOuterGap,
  };
}

type NormalizedPoolItem = AIThinkingClothingItem & {
  macroSlot: PreparedOrbitGarment['macroSlot'];
};

function normalizeAndInterleavePool(rawItems: AIThinkingClothingItem[] | undefined): {
  primaryAnchor: NormalizedPoolItem | null;
  interleavedRegular: NormalizedPoolItem[];
  totalPoolCount: number;
} {
  const seenUris = new Set<string>();
  const uniqueValid: NormalizedPoolItem[] = [];

  for (const item of rawItems || []) {
    if (!item) continue;
    const uri = usableProductImageUri(item.image);
    if (!uri || seenUris.has(uri)) continue;
    seenUris.add(uri);
    uniqueValid.push({
      ...item,
      image: uri,
      macroSlot: resolveGarmentMacroSlot(item),
    });
  }

  const anchors = uniqueValid.filter((i) => i.isAnchor);
  const primaryAnchor = anchors[0] ?? null;
  const regular = uniqueValid.filter((i) => i !== primaryAnchor);

  const slotBuckets: Record<PreparedOrbitGarment['macroSlot'], NormalizedPoolItem[]> = {
    top: [],
    outerwear: [],
    bottom: [],
    shoes: [],
    other: [],
  };
  for (const item of regular) {
    slotBuckets[item.macroSlot].push(item);
  }

  const slotOrder: PreparedOrbitGarment['macroSlot'][] = ['top', 'outerwear', 'bottom', 'shoes', 'other'];
  const interleavedRegular: NormalizedPoolItem[] = [];
  let added = true;
  while (added) {
    added = false;
    for (const slot of slotOrder) {
      const next = slotBuckets[slot].shift();
      if (next) {
        interleavedRegular.push(next);
        added = true;
      }
    }
  }

  return {
    primaryAnchor,
    interleavedRegular,
    totalPoolCount: (primaryAnchor ? 1 : 0) + interleavedRegular.length,
  };
}

function buildBundledFallbackOrbit(layout: OrbitStageLayout): PreparedOrbitGarment[] {
  const { orbitRadius, thumbWidth, thumbHeight } = layout;
  const count = BUNDLED_FALLBACK_GARMENTS.length;
  return BUNDLED_FALLBACK_GARMENTS.map((fb, idx) => {
    const angleDeg = (idx / count) * 360 - 90;
    const rad = (angleDeg * Math.PI) / 180;
    const cx = orbitRadius + Math.cos(rad) * orbitRadius;
    const cy = orbitRadius + Math.sin(rad) * orbitRadius;
    return {
      slotKey: `${fb.id}-${idx}`,
      id: fb.id,
      image: '',
      localFallback: fb.asset,
      macroSlot: fb.macroSlot,
      isAnchor: false,
      angleDeg,
      centerX: cx,
      centerY: cy,
      left: cx - thumbWidth / 2,
      top: cy - thumbHeight / 2,
      floatPhase: idx * 1.05,
    };
  });
}

function positionCircularNodes(
  items: NormalizedPoolItem[],
  layout: OrbitStageLayout,
  hasAnchor: boolean,
): PreparedOrbitGarment[] {
  const { orbitRadius, thumbWidth, thumbHeight } = layout;
  const count = items.length;
  return items.map((item, idx) => {
    const angleDeg = (idx / count) * 360 - 90;
    const rad = (angleDeg * Math.PI) / 180;
    const cx = orbitRadius + Math.cos(rad) * orbitRadius;
    const cy = orbitRadius + Math.sin(rad) * orbitRadius;
    return {
      slotKey: `slot-${idx}-${item.id}`,
      id: item.id,
      image: item.image,
      name: item.name,
      macroSlot: item.macroSlot,
      isAnchor: Boolean(hasAnchor && item.isAnchor && idx === 0),
      angleDeg,
      centerX: cx,
      centerY: cy,
      left: cx - thumbWidth / 2,
      top: cy - thumbHeight / 2,
      floatPhase: idx * 0.9,
    };
  });
}

function positionEllipticalOuterNodes(
  items: NormalizedPoolItem[],
  layout: DualOrbitStageLayout,
): PreparedOrbitGarment[] {
  const count = items.length;
  if (count === 0) return [];
  const { centerX, centerY, outerRadiusX, outerRadiusY, outerThumbWidth, outerThumbHeight } = layout;
  return items.map((item, idx) => {
    const angleDeg = (idx / count) * 360 - 90;
    const rad = (angleDeg * Math.PI) / 180;
    const cx = centerX + Math.cos(rad) * outerRadiusX;
    const cy = centerY + Math.sin(rad) * outerRadiusY;
    return {
      slotKey: `outer-${idx}-${item.id}`,
      id: item.id,
      image: item.image,
      name: item.name,
      macroSlot: item.macroSlot,
      isAnchor: false,
      angleDeg,
      centerX: cx,
      centerY: cy,
      left: cx - outerThumbWidth / 2,
      top: cy - outerThumbHeight / 2,
      floatPhase: idx * 0.72 + 0.4,
    };
  });
}

/**
 * Deduplicates usable clothing photos, prioritizes any anchored piece and
 * balances outfit slots around a single orbit so no adjacent clones or dead cards appear.
 */
export function prepareOrbitGarments(
  rawItems: AIThinkingClothingItem[] | undefined,
  layout: OrbitStageLayout,
): PreparedOrbitGarment[] {
  const { primaryAnchor, interleavedRegular, totalPoolCount } = normalizeAndInterleavePool(rawItems);
  if (totalPoolCount === 0) {
    return buildBundledFallbackOrbit(layout);
  }

  const ordered = primaryAnchor
    ? [primaryAnchor, ...interleavedRegular]
    : interleavedRegular;
  const capped = ordered.slice(0, 8);
  const targetCount = capped.length >= 4 ? Math.min(8, capped.length) : 6;
  const expanded: NormalizedPoolItem[] = [];
  for (let idx = 0; idx < targetCount; idx++) {
    expanded.push(capped[idx % capped.length]);
  }
  return positionCircularNodes(expanded, layout, Boolean(primaryAnchor));
}

/**
 * Selects a live non-duplicate batch across the full wardrobe/catalog pool for
 * dual-ring or single-ring display, keeping any anchored item locked in inner slot 0
 * and surfacing upcoming batch URIs for prefetching.
 */
export function selectOrbitBatch(
  rawItems: AIThinkingClothingItem[] | undefined,
  layout: DualOrbitStageLayout,
  batchIndex = 0,
): OrbitBatchResult {
  const { primaryAnchor, interleavedRegular, totalPoolCount } = normalizeAndInterleavePool(rawItems);

  if (totalPoolCount === 0) {
    return {
      innerGarments: buildBundledFallbackOrbit(layout),
      outerGarments: [],
      upcomingUris: [],
      totalPoolCount: 0,
      batchNumber: 1,
      hasMultipleBatches: false,
    };
  }

  const maxInner = layout.isDualRing ? layout.innerCount : INNER_RING_COUNT;
  if (totalPoolCount < 4) {
    const ordered = primaryAnchor
      ? [primaryAnchor, ...interleavedRegular]
      : interleavedRegular;
    const expanded: NormalizedPoolItem[] = [];
    for (let idx = 0; idx < INNER_RING_COUNT; idx++) {
      expanded.push(ordered[idx % ordered.length]);
    }
    return {
      innerGarments: positionCircularNodes(expanded, layout, Boolean(primaryAnchor)),
      outerGarments: [],
      upcomingUris: [],
      totalPoolCount,
      batchNumber: 1,
      hasMultipleBatches: false,
    };
  }

  const innerTarget = Math.min(maxInner, totalPoolCount);
  const remainingAfterInner = Math.max(0, totalPoolCount - innerTarget);
  const outerTarget = layout.isDualRing && remainingAfterInner >= 2
    ? Math.min(layout.outerCount, remainingAfterInner)
    : 0;

  const anchorOffset = primaryAnchor ? 1 : 0;
  const nonAnchorInnerSlots = Math.max(0, innerTarget - anchorOffset);
  const batchNonAnchorSlots = nonAnchorInnerSlots + outerTarget;
  const poolLen = interleavedRegular.length;
  const hasMultipleBatches = poolLen > batchNonAnchorSlots && batchNonAnchorSlots > 0;
  const safeBatch = hasMultipleBatches ? Math.max(0, Math.floor(batchIndex)) : 0;
  const startOffset = hasMultipleBatches ? (safeBatch * batchNonAnchorSlots) % poolLen : 0;

  const pickSlice = (offset: number, count: number): NormalizedPoolItem[] => {
    const picked: NormalizedPoolItem[] = [];
    for (let i = 0; i < count && i < poolLen; i++) {
      picked.push(interleavedRegular[(offset + i) % poolLen]);
    }
    return picked;
  };

  const batchRegular = pickSlice(startOffset, batchNonAnchorSlots);
  const innerRegular = batchRegular.slice(0, nonAnchorInnerSlots);
  const outerRegular = batchRegular.slice(nonAnchorInnerSlots, nonAnchorInnerSlots + outerTarget);
  const innerList = primaryAnchor ? [primaryAnchor, ...innerRegular] : innerRegular;

  const nextOffset = hasMultipleBatches ? ((safeBatch + 1) * batchNonAnchorSlots) % poolLen : 0;
  const upcomingUris = hasMultipleBatches
    ? pickSlice(nextOffset, batchNonAnchorSlots).map((item) => item.image)
    : [];

  return {
    innerGarments: positionCircularNodes(innerList, layout, Boolean(primaryAnchor)),
    outerGarments: positionEllipticalOuterNodes(outerRegular, layout),
    upcomingUris,
    totalPoolCount,
    batchNumber: safeBatch + 1,
    hasMultipleBatches,
  };
}

/**
 * Selects which orbiting garments are actively tethered in each of the 3 AI processes:
 * - Process 0 (Compose): connects 3-4 piece direction triads/quartets around the core.
 * - Process 1 (Critique): inspects complete 4-piece outfits or sliding garment pairs under the scan lens.
 * - Process 2 (Curate): holds the 4-piece ensemble while rotating the surgical polish slot.
 */
export function activePairingIndices(
  processIndex: number,
  tick: number,
  slotCount: number,
  hasAnchor = false,
): number[] {
  if (slotCount <= 0) return [];
  const norm = (idx: number) => ((idx % slotCount) + slotCount) % slotCount;

  // Process 0 (Compose): link 3-4 well-spaced garments as an outfit triad/quartet.
  if (processIndex <= 0) {
    const target = Math.min(tick % 2 === 0 ? 3 : 4, slotCount);
    const picks = new Set<number>();
    if (hasAnchor) picks.add(0);
    const offset = norm(tick);
    const stride = Math.max(1, Math.floor(slotCount / target));
    for (let k = 0; picks.size < target && k < slotCount * 2; k++) {
      picks.add(norm(offset + k * stride));
    }
    return [...picks];
  }

  // Process 1 (Critique): inspect complete look ensembles / opposing pairs under the lens sweep.
  if (processIndex === 1) {
    const target = Math.min(4, slotCount);
    const picks = new Set<number>();
    if (hasAnchor) picks.add(0);
    const base = norm(tick * 2);
    const stride = Math.max(1, Math.floor(slotCount / target));
    for (let k = 0; picks.size < target && k < slotCount * 2; k++) {
      picks.add(norm(base + k * stride));
    }
    return [...picks];
  }

  // Process 2 (Curate): stable 4-piece curated constellation.
  const target = Math.min(4, slotCount);
  const picks = new Set<number>();
  if (hasAnchor) picks.add(0);
  const offset = norm(tick);
  const stride = Math.max(1, Math.floor(slotCount / target));
  for (let k = 0; picks.size < target && k < slotCount * 2; k++) {
    picks.add(norm(offset + k * stride + (k > 0 && tick % 2 === 1 ? 1 : 0)));
  }
  for (let k = 0; picks.size < target && k < slotCount; k++) {
    picks.add(norm(offset + k));
  }
  return [...picks];
}

/**
 * During Process 3 (Curate), picks one non-anchor active garment index representing
 * the surgical 1-slot polish target so the user sees a slot actively being refined.
 */
export function activeSurgicalSwapIndex(
  processIndex: number,
  tick: number,
  activeIndices: readonly number[],
  hasAnchor = false,
): number | null {
  if (processIndex !== 2 || tick % 3 === 2 || activeIndices.length === 0) return null;
  const candidates = hasAnchor
    ? activeIndices.filter((idx) => idx !== 0)
    : [...activeIndices];
  if (candidates.length === 0) return null;
  return candidates[tick % candidates.length];
}
