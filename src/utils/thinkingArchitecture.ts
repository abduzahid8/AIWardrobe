import { usableProductImageUri } from '../components/ProductImageFallback';

export type AtelierStageIndex = 0 | 1 | 2;
export type AtelierStageId = 'director' | 'critic' | 'editor';
export type GarmentSlotId = 'top' | 'outerwear' | 'bottom' | 'shoes';

export interface AtelierStageTheme {
  index: AtelierStageIndex;
  id: AtelierStageId;
  accent: string;
  secondary: string;
  glow: string;
  border: string;
  softFill: string;
}

export interface AtelierTimings {
  toStage2Ms: number;
  swapOffsetMs: number | null;
  toStage3Ms: number;
  revealHoldMs: number;
  editorFocusCycleMs: number;
}

export interface ResolvedOutfitPreviewItem {
  id: string;
  image: string;
  slot: GarmentSlotId;
}

export interface ResolvedOutfitPreview {
  id: string;
  title?: string;
  items: ResolvedOutfitPreviewItem[];
}

export interface AtelierAnchorInput {
  id?: string;
  name?: string;
  macroCategory?: string;
  image?: string;
}

export interface RawPreviewItemInput {
  id?: string;
  image?: string;
  imageUrl?: string;
  name?: string;
  type?: string;
  category?: string;
  macroCategory?: string;
}

export interface RawPreviewOutfitInput {
  id?: string;
  title?: string;
  concept?: { title?: string };
  items?: RawPreviewItemInput[];
}

export const ATELIER_STAGE_THEMES: readonly [
  AtelierStageTheme,
  AtelierStageTheme,
  AtelierStageTheme,
] = [
  {
    index: 0,
    id: 'director',
    accent: '#1D4ED8',
    secondary: '#C99B4E',
    glow: 'rgba(29, 78, 216, 0.14)',
    border: 'rgba(29, 78, 216, 0.24)',
    softFill: 'rgba(29, 78, 216, 0.08)',
  },
  {
    index: 1,
    id: 'critic',
    accent: '#4F46E5',
    secondary: '#2563EB',
    glow: 'rgba(79, 70, 229, 0.14)',
    border: 'rgba(79, 70, 229, 0.24)',
    softFill: 'rgba(79, 70, 229, 0.08)',
  },
  {
    index: 2,
    id: 'editor',
    accent: '#059669',
    secondary: '#C99B4E',
    glow: 'rgba(5, 150, 105, 0.14)',
    border: 'rgba(5, 150, 105, 0.26)',
    softFill: 'rgba(5, 150, 105, 0.09)',
  },
];

const SLOT_ORDER: readonly GarmentSlotId[] = ['top', 'outerwear', 'bottom', 'shoes'];

/** Returns Midnight Atelier stage transition and reveal timings tuned to engine latency. */
export function resolveAtelierTimings(engine?: string): AtelierTimings {
  if (engine === 'stylist5') {
    return {
      toStage2Ms: 2600,
      swapOffsetMs: null,
      toStage3Ms: 5600,
      revealHoldMs: 1050,
      editorFocusCycleMs: 2800,
    };
  }
  return {
    toStage2Ms: 11000,
    swapOffsetMs: 5200,
    toStage3Ms: 25000,
    revealHoldMs: 1050,
    editorFocusCycleMs: 3600,
  };
}

/** Visual Critic stage applies only when Stylist 6 runs with NVIDIA visual inspection enabled. */
export function isVisualCriticStage(engine?: string, nvidiaVisual?: boolean): boolean {
  return engine !== 'stylist5' && nvidiaVisual === true;
}

/** Maps a requested style name to 4 harmonious editorial palette swatches. */
export function resolveStylePaletteSwatches(
  styleName?: string,
): readonly [string, string, string, string] {
  const normalized = String(styleName || '').trim().toLowerCase();
  if (/(old[\s_-]?money|олд[\s_-]?мани)/.test(normalized)) {
    return ['#F5EFE6', '#C6A378', '#152C4E', '#3E2723'];
  }
  if (/(minimal(?:ism)?|минимализм)/.test(normalized)) {
    return ['#F3F1EC', '#94A3B8', '#1E3A5F', '#111827'];
  }
  if (/(classic|классик\w*|formal|business)/.test(normalized)) {
    return ['#F8FAFC', '#64748B', '#0F172A', '#7C4A27'];
  }
  if (/(streetwear|стритвир|urban)/.test(normalized)) {
    return ['#F4F4F5', '#526047', '#27272A', '#3B82F6'];
  }
  if (/(casual|кэжуал|smart)/.test(normalized)) {
    return ['#F1F5F9', '#6B8CAE', '#263850', '#8C6239'];
  }
  return ['#F5F0E8', '#93A8C8', '#1A2D4F', '#C9A96E'];
}

function classifySlotId(
  item: Pick<RawPreviewItemInput, 'macroCategory' | 'category' | 'type' | 'name'>,
): GarmentSlotId {
  const macro = String(item.macroCategory || '').trim().toLowerCase();
  if (macro === 'top' || macro === 'outerwear' || macro === 'bottom' || macro === 'shoes') {
    return macro;
  }
  const combined = `${item.type || ''} ${item.category || ''} ${item.name || ''}`.toLowerCase();
  if (/\b(?:(?:shoe|sneaker|boot|loafer|sandal|trainer|heel|mule|slipper|oxford)s?|derby|derbies|footwear)\b/.test(combined)) {
    return 'shoes';
  }
  if (/\b(?:(?:pant|trouser|jean|chino|short|skirt|bottom|jogger|legging)s?|lower[_\s-]?body)\b/.test(combined)) {
    return 'bottom';
  }
  if (/\b(?:(?:jacket|coat|blazer|cardigan|sweater|knit|hoodie|vest|bomber|parka|overcoat|pullover|layer)s?|trench(?:es)?|outerwear)\b/.test(combined)) {
    return 'outerwear';
  }
  if (/\b(?:(?:shirt|tee|t-shirt|polo|blouse|top|henley|camisole)s?|upper[_\s-]?body)\b/.test(combined)) {
    return 'top';
  }
  return 'top';
}

/** Validates a pinned anchor item photo and resolves its garment slot, or null if unusable. */
export function resolveAnchorSlot(
  anchor?: AtelierAnchorInput | null,
): { slot: GarmentSlotId; image: string } | null {
  if (!anchor) return null;
  const image = usableProductImageUri(anchor.image);
  if (!image) return null;
  return {
    slot: classifySlotId(anchor),
    image,
  };
}

/** Extracts up to 3 resolved outfit previews with up to 4 verified real-photo items each. */
export function extractResolvedOutfitPreviews(
  rawOutfits?: RawPreviewOutfitInput[] | null,
): ResolvedOutfitPreview[] {
  if (!Array.isArray(rawOutfits) || rawOutfits.length === 0) {
    return [];
  }

  const previews: ResolvedOutfitPreview[] = [];
  for (const [outfitIdx, outfit] of rawOutfits.slice(0, 3).entries()) {
    if (!outfit || typeof outfit !== 'object') continue;
    const rawItems = Array.isArray(outfit.items) ? outfit.items : [];
    const seenUris = new Set<string>();
    const validItems: ResolvedOutfitPreviewItem[] = [];

    for (const [itemIdx, item] of rawItems.entries()) {
      if (!item || typeof item !== 'object') continue;
      const image = usableProductImageUri(item.image) || usableProductImageUri(item.imageUrl);
      if (!image || seenUris.has(image)) continue;
      seenUris.add(image);
      validItems.push({
        id: item.id ? String(item.id) : `item-${outfitIdx}-${itemIdx}`,
        image,
        slot: classifySlotId(item),
      });
    }

    if (validItems.length === 0) continue;

    validItems.sort((a, b) => SLOT_ORDER.indexOf(a.slot) - SLOT_ORDER.indexOf(b.slot));

    const titleCandidate =
      typeof outfit.title === 'string' && outfit.title.trim()
        ? outfit.title.trim()
        : typeof outfit.concept?.title === 'string' && outfit.concept.title.trim()
          ? outfit.concept.title.trim()
          : undefined;

    previews.push({
      id: outfit.id ? String(outfit.id) : `outfit-${outfitIdx}`,
      ...(titleCandidate ? { title: titleCandidate } : {}),
      items: validItems.slice(0, 4),
    });
  }

  return previews;
}

export interface RunwayCardItem {
  id: string;
  uri: string | null;
  slot: GarmentSlotId;
  fallbackVariant: number;
}

export interface RunwayRows {
  upperRow: RunwayCardItem[]; // length 8: interleaved tops & outerwear
  lowerRow: RunwayCardItem[]; // length 8: interleaved bottoms & shoes
}

const RUNWAY_ROW_LENGTH = 8;

interface PoolEntry {
  id: string;
  uri: string;
  slot: GarmentSlotId;
}

function buildSingleRunwayRow(params: {
  rowKey: 'upper' | 'lower';
  slotPair: readonly [GarmentSlotId, GarmentSlotId];
  anchorSlot: { slot: GarmentSlotId; image: string } | null;
  anchorId?: string;
  bySlot: Record<GarmentSlotId, PoolEntry[]>;
  globallyUsed: Set<string>;
  variantOffset: number;
}): {
  cards: Array<RunwayCardItem | null>;
  targetSlots: GarmentSlotId[];
} {
  const { rowKey, slotPair, anchorSlot, anchorId, bySlot, globallyUsed, variantOffset } = params;
  const anchorInRow =
    anchorSlot !== null && (anchorSlot.slot === slotPair[0] || anchorSlot.slot === slotPair[1]);

  const orderedPair: readonly [GarmentSlotId, GarmentSlotId] =
    anchorInRow && anchorSlot.slot === slotPair[1] ? [slotPair[1], slotPair[0]] : slotPair;

  const targetSlots: GarmentSlotId[] = Array.from(
    { length: RUNWAY_ROW_LENGTH },
    (_, index) => orderedPair[index % 2],
  );
  const cards: Array<RunwayCardItem | null> = new Array(RUNWAY_ROW_LENGTH).fill(null);

  const takeFromSlot = (slot: GarmentSlotId): PoolEntry | null => {
    const queue = bySlot[slot];
    while (queue.length > 0) {
      const next = queue.shift()!;
      if (!globallyUsed.has(next.uri)) {
        globallyUsed.add(next.uri);
        return next;
      }
    }
    return null;
  };

  for (let i = 0; i < RUNWAY_ROW_LENGTH; i += 1) {
    const targetSlot = targetSlots[i];
    if (i === 0 && anchorInRow && anchorSlot) {
      globallyUsed.add(anchorSlot.image);
      cards[0] = {
        id: anchorId ? String(anchorId) : `runway-${rowKey}-anchor`,
        uri: anchorSlot.image,
        slot: targetSlot,
        fallbackVariant: variantOffset,
      };
      continue;
    }

    const match = takeFromSlot(targetSlot) ?? takeFromSlot(targetSlot === orderedPair[0] ? orderedPair[1] : orderedPair[0]);
    if (match) {
      cards[i] = {
        id: match.id,
        uri: match.uri,
        slot: targetSlot,
        fallbackVariant: variantOffset + i,
      };
    }
  }

  return { cards, targetSlots };
}

/**
 * Builds two immutable 8-card runway rows (upper: tops/outerwear, lower: bottoms/shoes)
 * for GPU-driven Stage 1 marquee motion without source-mutating JS timers.
 */
export function buildRunwayRows(
  clothingItems?: RawPreviewItemInput[] | null,
  anchorItem?: AtelierAnchorInput | null,
): RunwayRows {
  const resolvedAnchor = resolveAnchorSlot(anchorItem);
  const seenUris = new Set<string>();
  if (resolvedAnchor) {
    seenUris.add(resolvedAnchor.image);
  }

  const bySlot: Record<GarmentSlotId, PoolEntry[]> = {
    top: [],
    outerwear: [],
    bottom: [],
    shoes: [],
  };
  const allEntries: PoolEntry[] = [];

  for (const [idx, raw] of (clothingItems ?? []).entries()) {
    if (!raw || typeof raw !== 'object') continue;
    const uri = usableProductImageUri(raw.image ?? raw.imageUrl);
    if (!uri || seenUris.has(uri)) continue;
    seenUris.add(uri);
    const slot = classifySlotId(raw);
    const entry: PoolEntry = {
      id: raw.id ? String(raw.id) : `runway-pool-${idx}`,
      uri,
      slot,
    };
    bySlot[slot].push(entry);
    allEntries.push(entry);
  }

  const globallyUsed = new Set<string>();
  const upperBuild = buildSingleRunwayRow({
    rowKey: 'upper',
    slotPair: ['top', 'outerwear'],
    anchorSlot: resolvedAnchor,
    anchorId: anchorItem?.id,
    bySlot,
    globallyUsed,
    variantOffset: 0,
  });
  const lowerBuild = buildSingleRunwayRow({
    rowKey: 'lower',
    slotPair: ['bottom', 'shoes'],
    anchorSlot: resolvedAnchor,
    anchorId: anchorItem?.id,
    bySlot,
    globallyUsed,
    variantOffset: RUNWAY_ROW_LENGTH,
  });

  const remainingEntries = allEntries.filter((entry) => !globallyUsed.has(entry.uri));

  const finalizeRow = (
    rowKey: 'upper' | 'lower',
    build: { cards: Array<RunwayCardItem | null>; targetSlots: GarmentSlotId[] },
    variantOffset: number,
  ): RunwayCardItem[] =>
    build.cards.map((existing, index) => {
      if (existing) return existing;
      const leftover = remainingEntries.shift();
      if (leftover) {
        globallyUsed.add(leftover.uri);
        return {
          id: leftover.id,
          uri: leftover.uri,
          slot: build.targetSlots[index],
          fallbackVariant: variantOffset + index,
        };
      }
      return {
        id: `runway-${rowKey}-fallback-${index}`,
        uri: null,
        slot: build.targetSlots[index],
        fallbackVariant: variantOffset + index,
      };
    });

  return {
    upperRow: finalizeRow('upper', upperBuild, 0),
    lowerRow: finalizeRow('lower', lowerBuild, RUNWAY_ROW_LENGTH),
  };
}

/** Joins only non-empty real user context signals into a concise single-line ribbon. */
export interface StagePreviewPhotos {
  slots: Record<GarmentSlotId, string | null>;
  swapReplacementUri: string | null;
  fanLooks: [
    Record<GarmentSlotId, string | null>,
    Record<GarmentSlotId, string | null>,
    Record<GarmentSlotId, string | null>,
  ];
  poolUris: string[];
  slotPools: Record<GarmentSlotId, string[]>;
  prefetchUris: string[];
}

/**
 * Deterministically maps available catalog or wardrobe items plus any pinned
 * anchor garment into slot preview photos for the 3-stage thinking theater.
 */
export function resolveStagePreviewPhotos(
  clothingItems?: RawPreviewItemInput[] | null,
  anchorItem?: AtelierAnchorInput | null,
): StagePreviewPhotos {
  const slots: Record<GarmentSlotId, string | null> = {
    top: null,
    outerwear: null,
    bottom: null,
    shoes: null,
  };
  const bySlot: Record<GarmentSlotId, string[]> = {
    top: [],
    outerwear: [],
    bottom: [],
    shoes: [],
  };
  const allUris: string[] = [];
  const seenPool = new Set<string>();

  const resolvedAnchor = resolveAnchorSlot(anchorItem);
  if (resolvedAnchor) {
    slots[resolvedAnchor.slot] = resolvedAnchor.image;
    seenPool.add(resolvedAnchor.image);
    allUris.push(resolvedAnchor.image);
    bySlot[resolvedAnchor.slot].push(resolvedAnchor.image);
  }

  for (const raw of clothingItems ?? []) {
    if (!raw) continue;
    const uri = usableProductImageUri(raw.image ?? raw.imageUrl);
    if (!uri || seenPool.has(uri)) continue;
    seenPool.add(uri);
    allUris.push(uri);
    const slot = classifySlotId(raw);
    bySlot[slot].push(uri);
  }

  const assigned = new Set<string>();
  if (resolvedAnchor) {
    assigned.add(resolvedAnchor.image);
  }

  for (const slot of SLOT_ORDER) {
    if (slots[slot]) continue;
    const match = bySlot[slot].find((uri) => !assigned.has(uri));
    if (match) {
      slots[slot] = match;
      assigned.add(match);
    }
  }

  for (const slot of SLOT_ORDER) {
    if (slots[slot]) continue;
    const fallback = allUris.find((uri) => !assigned.has(uri));
    if (fallback) {
      slots[slot] = fallback;
      assigned.add(fallback);
    }
  }

  const swapTargetSlot: GarmentSlotId = resolvedAnchor?.slot === 'shoes' ? 'outerwear' : 'shoes';
  const currentInSlots = new Set<string>(
    SLOT_ORDER.map((slot) => slots[slot]).filter((uri): uri is string => Boolean(uri)),
  );
  const swapReplacementUri =
    bySlot[swapTargetSlot].find((uri) => !currentInSlots.has(uri)) ??
    allUris.find((uri) => !currentInSlots.has(uri)) ??
    null;

  const buildFanLook = (lookIndex: number): Record<GarmentSlotId, string | null> => {
    const next: Record<GarmentSlotId, string | null> = {
      top: null,
      outerwear: null,
      bottom: null,
      shoes: null,
    };
    const usedInLook = new Set<string>();
    if (resolvedAnchor) {
      next[resolvedAnchor.slot] = resolvedAnchor.image;
      usedInLook.add(resolvedAnchor.image);
    }

    for (let slotIdx = 0; slotIdx < SLOT_ORDER.length; slotIdx += 1) {
      const slot = SLOT_ORDER[slotIdx];
      if (next[slot]) continue;
      const base = slots[slot];
      const candidates = [
        ...(base ? [base] : []),
        ...bySlot[slot].filter((uri) => uri !== base),
      ];
      if (candidates.length > 0) {
        const picked =
          candidates.find((_, idx) => idx === lookIndex % candidates.length) ?? candidates[0];
        next[slot] = picked;
        usedInLook.add(picked);
      } else if (allUris.length > 0) {
        const offset = (lookIndex + slotIdx) % allUris.length;
        const rotated = allUris.slice(offset).concat(allUris.slice(0, offset));
        next[slot] = rotated.find((uri) => !usedInLook.has(uri)) ?? rotated[0] ?? null;
        if (next[slot]) usedInLook.add(next[slot]!);
      }
    }
    return next;
  };

  const fanLooks: [
    Record<GarmentSlotId, string | null>,
    Record<GarmentSlotId, string | null>,
    Record<GarmentSlotId, string | null>,
  ] = [buildFanLook(0), buildFanLook(1), buildFanLook(2)];

  const nonAnchorUris = resolvedAnchor
    ? allUris.filter((uri) => uri !== resolvedAnchor.image)
    : allUris;

  const slotPools: Record<GarmentSlotId, string[]> = {
    top: [],
    outerwear: [],
    bottom: [],
    shoes: [],
  };

  for (let slotIdx = 0; slotIdx < SLOT_ORDER.length; slotIdx += 1) {
    const slot = SLOT_ORDER[slotIdx];
    if (resolvedAnchor && resolvedAnchor.slot === slot) {
      slotPools[slot] = [resolvedAnchor.image];
      continue;
    }
    const base = slots[slot];
    const slotMatches = bySlot[slot];
    if (slotMatches.length > 0) {
      const deduped = [
        ...(base ? [base] : []),
        ...slotMatches.filter((uri) => uri !== base),
      ];
      slotPools[slot] = deduped.slice(0, 6);
    } else if (allUris.length > 0) {
      const sourceList = nonAnchorUris.length > 0 ? nonAnchorUris : allUris;
      const offset = slotIdx % sourceList.length;
      const rotated = sourceList.slice(offset).concat(sourceList.slice(0, offset));
      const combined = [
        ...(base ? [base] : []),
        ...rotated.filter((uri) => uri !== base),
      ];
      slotPools[slot] = combined.slice(0, 6);
    }
  }

  const poolUris: string[] = [];
  const seenPoolUris = new Set<string>();
  const pushPoolUri = (uri: string | null | undefined) => {
    if (!uri || seenPoolUris.has(uri) || poolUris.length >= 24) return;
    seenPoolUris.add(uri);
    poolUris.push(uri);
  };
  if (resolvedAnchor) {
    pushPoolUri(resolvedAnchor.image);
  }
  const maxRound = Math.max(0, ...SLOT_ORDER.map((slot) => bySlot[slot].length));
  for (let round = 0; round < maxRound && poolUris.length < 24; round += 1) {
    for (const slot of SLOT_ORDER) {
      if (round < bySlot[slot].length) {
        pushPoolUri(bySlot[slot][round]);
      }
    }
  }
  for (const uri of allUris) {
    pushPoolUri(uri);
  }

  const runwayRows = buildRunwayRows(clothingItems, anchorItem);
  const stage2Lookboards = buildStage2Lookboards(clothingItems, anchorItem);

  const prefetchSet = new Set<string>();
  for (const slot of SLOT_ORDER) {
    if (slots[slot]) prefetchSet.add(slots[slot]!);
  }
  if (swapReplacementUri) prefetchSet.add(swapReplacementUri);
  for (const look of fanLooks) {
    for (const slot of SLOT_ORDER) {
      if (look[slot]) prefetchSet.add(look[slot]!);
    }
  }
  for (const lookboard of stage2Lookboards) {
    for (const slot of SLOT_ORDER) {
      if (lookboard.items[slot]) prefetchSet.add(lookboard.items[slot]!);
    }
    if (lookboard.swapReplacementUri) prefetchSet.add(lookboard.swapReplacementUri);
  }
  for (const card of [...runwayRows.upperRow, ...runwayRows.lowerRow]) {
    if (card.uri) prefetchSet.add(card.uri);
  }
  for (const slot of SLOT_ORDER) {
    for (const uri of slotPools[slot]) {
      prefetchSet.add(uri);
    }
  }
  for (const uri of poolUris) {
    prefetchSet.add(uri);
  }

  return {
    slots,
    swapReplacementUri,
    fanLooks,
    poolUris,
    slotPools,
    prefetchUris: Array.from(prefetchSet).slice(0, 24),
  };
}

/** Formats the scanned catalog/wardrobe pool size for live funnel telemetry. */
export function formatPoolLabel(
  poolCount?: number,
  poolHasMore?: boolean,
  fallbackItemCount?: number,
): string | null {
  const count =
    typeof poolCount === 'number' && Number.isFinite(poolCount) && poolCount > 0
      ? Math.round(poolCount)
      : typeof fallbackItemCount === 'number' &&
          Number.isFinite(fallbackItemCount) &&
          fallbackItemCount > 0
        ? Math.round(fallbackItemCount)
        : 0;
  if (count <= 0) return null;
  return poolHasMore === true ? `${count}+` : String(count);
}

export function buildContextRibbon(params: {
  styleName?: string;
  occasionLabel?: string;
  weatherTemp?: number;
  budgetLabel?: string;
  sourceLabel?: string;
}): string {
  const parts: string[] = [];
  const pushTrimmed = (val?: string) => {
    if (typeof val === 'string' && val.trim().length > 0) {
      parts.push(val.trim());
    }
  };

  pushTrimmed(params.styleName);
  pushTrimmed(params.occasionLabel);
  if (typeof params.weatherTemp === 'number' && Number.isFinite(params.weatherTemp)) {
    parts.push(`${Math.round(params.weatherTemp)}°C`);
  }
  pushTrimmed(params.budgetLabel);
  pushTrimmed(params.sourceLabel);

  return parts.join(' · ');
}

export type MakerScreenPhase = 'setup' | 'thinking' | 'results';

/**
 * Resolves the outfit-maker screen phase monotonically so reveal hold never
 * flashes results prematurely or reverts back into thinking.
 */
export function resolveMakerScreenPhase(params: {
  loading: boolean;
  outfitsCount: number;
  isRevealingOutfits: boolean;
}): MakerScreenPhase {
  if (params.loading || params.isRevealingOutfits) {
    return 'thinking';
  }
  if (params.outfitsCount > 0) {
    return 'results';
  }
  return 'setup';
}

export interface Stage2Lookboard {
  id: string;
  lookNumber: number; // 1..5
  items: Record<GarmentSlotId, string | null>;
  isSwapLook: boolean; // true strictly on index 1 (Look 2)
  swapSlot: GarmentSlotId; // 'outerwear' if anchor is 'shoes', else 'shoes'
  swapReplacementUri: string | null;
}

const STAGE2_LOOKBOARD_COUNT = 5;

/**
 * Builds 5 complete 4-slot lookboards for the Stage 2 Vision AI conveyor,
 * pinning any valid anchor item and configuring a surgical swap on Look 2.
 */
export function buildStage2Lookboards(
  clothingItems?: RawPreviewItemInput[] | null,
  anchorItem?: AtelierAnchorInput | null,
): Stage2Lookboard[] {
  const resolvedAnchor = resolveAnchorSlot(anchorItem);
  const seenUris = new Set<string>();
  if (resolvedAnchor) {
    seenUris.add(resolvedAnchor.image);
  }

  const bySlot: Record<GarmentSlotId, string[]> = {
    top: [],
    outerwear: [],
    bottom: [],
    shoes: [],
  };
  const allPoolUris: string[] = [];

  for (const raw of clothingItems ?? []) {
    if (!raw || typeof raw !== 'object') continue;
    const uri = usableProductImageUri(raw.image ?? raw.imageUrl);
    if (!uri || seenUris.has(uri)) continue;
    seenUris.add(uri);
    const slot = classifySlotId(raw);
    bySlot[slot].push(uri);
    allPoolUris.push(uri);
  }

  const swapSlot: GarmentSlotId = resolvedAnchor?.slot === 'shoes' ? 'outerwear' : 'shoes';

  return Array.from({ length: STAGE2_LOOKBOARD_COUNT }, (_, idx): Stage2Lookboard => {
    const items: Record<GarmentSlotId, string | null> = {
      top: null,
      outerwear: null,
      bottom: null,
      shoes: null,
    };
    const usedInLook = new Set<string>();

    if (resolvedAnchor) {
      items[resolvedAnchor.slot] = resolvedAnchor.image;
      usedInLook.add(resolvedAnchor.image);
    }

    for (let slotIdx = 0; slotIdx < SLOT_ORDER.length; slotIdx += 1) {
      const slot = SLOT_ORDER[slotIdx];
      if (items[slot]) continue;

      const candidates = bySlot[slot];
      if (candidates.length > 0) {
        let picked = candidates[idx % candidates.length];
        for (let offset = 0; offset < candidates.length; offset += 1) {
          const candidate = candidates[(idx + offset) % candidates.length];
          if (!usedInLook.has(candidate)) {
            picked = candidate;
            break;
          }
        }
        items[slot] = picked;
        usedInLook.add(picked);
      } else if (allPoolUris.length > 0) {
        const start = (idx + slotIdx) % allPoolUris.length;
        const rotated = allPoolUris.slice(start).concat(allPoolUris.slice(0, start));
        const fallback = rotated.find((uri) => !usedInLook.has(uri)) ?? rotated[0] ?? null;
        items[slot] = fallback;
        if (fallback) usedInLook.add(fallback);
      }
    }

    const isSwapLook = idx === 1;
    let swapReplacementUri: string | null = null;
    if (isSwapLook) {
      const currentSwapUri = items[swapSlot];
      swapReplacementUri =
        bySlot[swapSlot].find((uri) => uri !== currentSwapUri && !usedInLook.has(uri)) ??
        bySlot[swapSlot].find((uri) => uri !== currentSwapUri) ??
        allPoolUris.find((uri) => uri !== currentSwapUri && !usedInLook.has(uri)) ??
        allPoolUris.find((uri) => uri !== currentSwapUri) ??
        null;
    }

    return {
      id: `stage2-look-${idx + 1}`,
      lookNumber: idx + 1,
      items,
      isSwapLook,
      swapSlot,
      swapReplacementUri,
    };
  });
}
