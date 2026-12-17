import { usableProductImageUri } from '../components/ProductImageFallback';

export type ThinkingActIndex = 0 | 1 | 2;
export type ThinkingActId = 'compose' | 'critique' | 'curate';

export interface ThinkingActPalette {
  id: ThinkingActId;
  accent: string;
  secondary: string;
  softGlow: string;
  softBorder: string;
  boardTint: string;
}

export interface ChoreographyClothingItem {
  id: string;
  image: string;
  name?: string;
  type?: string;
  category?: string;
  macroCategory?: string;
  isAnchor?: boolean;
}

export type GarmentBucket = 'top' | 'outerwear' | 'bottom' | 'shoes' | 'other';

export interface SelectedGarmentSlot {
  key: string;
  uri: string;
  bucket: GarmentBucket;
  isAnchor: boolean;
  fallbackIndex: number; // 0..5
}

export interface CardTargetPose {
  x: number;
  y: number;
  scale: number;
  rotateDeg: number;
  opacity: number;
  zIndex: number;
  showSeal: boolean;
  highlight: boolean;
}

export interface ChoreographyStageLayout {
  width: number;
  height: number;
  cx: number;
  cy: number;
  cardW: number;
  cardH: number;
  orbitRadius: number;
  orbitBaseAnglesDeg: readonly [number, number, number, number, number, number];
  boardWidth: number;
  boardHeight: number;
  critiquePoses: readonly [CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose];
  critiqueSwappedPoses: readonly [CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose];
  fanPosesByFocus: readonly [
    readonly [CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose],
    readonly [CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose],
    readonly [CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose, CardTargetPose],
  ];
}

export interface ThinkingTimings {
  toAct2Ms: number;
  toSwapOffsetMs: number | null;
  toAct3Ms: number;
  subtitleFlipMs: number;
  fanFocusCycleMs: number;
}

type SixCardPoses = readonly [
  CardTargetPose,
  CardTargetPose,
  CardTargetPose,
  CardTargetPose,
  CardTargetPose,
  CardTargetPose,
];

export const THINKING_ACT_PALETTES: readonly [
  ThinkingActPalette,
  ThinkingActPalette,
  ThinkingActPalette,
] = [
  {
    id: 'compose',
    accent: '#2B5CE9',
    secondary: '#527FF2',
    softGlow: 'rgba(43, 92, 233, 0.14)',
    softBorder: 'rgba(43, 92, 233, 0.24)',
    boardTint: 'rgba(43, 92, 233, 0.06)',
  },
  {
    id: 'critique',
    accent: '#5B4CE9',
    secondary: '#7E72F2',
    softGlow: 'rgba(91, 76, 233, 0.15)',
    softBorder: 'rgba(91, 76, 233, 0.26)',
    boardTint: 'rgba(91, 76, 233, 0.06)',
  },
  {
    id: 'curate',
    accent: '#0F8A5F',
    secondary: '#10B981',
    softGlow: 'rgba(15, 138, 95, 0.14)',
    softBorder: 'rgba(15, 138, 95, 0.26)',
    boardTint: 'rgba(15, 138, 95, 0.06)',
  },
];

const BUCKET_ORDER: readonly GarmentBucket[] = ['top', 'outerwear', 'bottom', 'shoes', 'other'];
const FALLBACK_BUCKETS: readonly GarmentBucket[] = [
  'top',
  'outerwear',
  'bottom',
  'shoes',
  'top',
  'outerwear',
];

const ORBIT_BASE_ANGLES_DEG = [-90, -30, 30, 90, 150, 210] as const;

const FAN_LOOK_CARD_PAIRS: readonly [readonly [number, number], readonly [number, number], readonly [number, number]] = [
  [0, 3],
  [4, 2],
  [5, 1],
];

/** Returns act transition and subtitle timings tuned to Stylist 5 vs Stylist 6 latency. */
export function resolveThinkingTimings(engine?: string): ThinkingTimings {
  if (engine === 'stylist5') {
    return {
      toAct2Ms: 2800,
      toSwapOffsetMs: null,
      toAct3Ms: 6200,
      subtitleFlipMs: 2400,
      fanFocusCycleMs: 3200,
    };
  }
  return {
    toAct2Ms: 7500,
    toSwapOffsetMs: 5000,
    toAct3Ms: 17500,
    subtitleFlipMs: 4200,
    fanFocusCycleMs: 3800,
  };
}

/** Visual photo critique applies only when Stylist 6 runs with NVIDIA visual inspection enabled. */
export function isVisualCritiqueEnabled(engine?: string, nvidiaVisual?: boolean): boolean {
  return engine !== 'stylist5' && nvidiaVisual === true;
}

function classifyGarmentBucket(
  item: Pick<ChoreographyClothingItem, 'macroCategory' | 'category' | 'type' | 'name'>,
): GarmentBucket {
  const macro = String(item.macroCategory || '').trim().toLowerCase();
  if (macro === 'top' || macro === 'outerwear' || macro === 'bottom' || macro === 'shoes') {
    return macro;
  }
  const combined = `${item.type || ''} ${item.category || ''} ${item.name || ''}`.toLowerCase();
  if (/\b(?:(?:shoe|sneaker|boot|loafer|sandal|trainer|heel|mule)s?|derby|derbies|footwear)\b/.test(combined)) {
    return 'shoes';
  }
  if (/\b(?:(?:pant|trouser|jean|chino|short|skirt|bottom)s?|lower[_\s-]?body)\b/.test(combined)) {
    return 'bottom';
  }
  if (/\b(?:(?:jacket|coat|blazer|cardigan|sweater|knit|hoodie|vest|bomber)s?|trench(?:es)?|outerwear)\b/.test(combined)) {
    return 'outerwear';
  }
  if (/\b(?:(?:shirt|tee|t-shirt|polo|blouse|top)s?|upper[_\s-]?body)\b/.test(combined)) {
    return 'top';
  }
  return 'other';
}

/** Selects up to 6 unique valid garment slots: anchor first, then round-robin by garment bucket. */
export function selectChoreographyGarments(
  items?: ChoreographyClothingItem[],
): SelectedGarmentSlot[] {
  const seenUris = new Set<string>();
  const uniqueValid: Array<{
    uri: string;
    bucket: GarmentBucket;
    isAnchor: boolean;
  }> = [];

  for (const item of items || []) {
    if (!item) continue;
    const uri = usableProductImageUri(item.image);
    if (!uri || seenUris.has(uri)) continue;
    seenUris.add(uri);
    uniqueValid.push({
      uri,
      bucket: classifyGarmentBucket(item),
      isAnchor: Boolean(item.isAnchor),
    });
  }

  const primaryAnchor = uniqueValid.find((item) => item.isAnchor) ?? null;
  const remaining = uniqueValid.filter((item) => item !== primaryAnchor);

  const buckets: Record<GarmentBucket, typeof uniqueValid> = {
    top: [],
    outerwear: [],
    bottom: [],
    shoes: [],
    other: [],
  };
  for (const entry of remaining) {
    buckets[entry.bucket].push(entry);
  }

  const ordered: typeof uniqueValid = [];
  if (primaryAnchor) {
    ordered.push(primaryAnchor);
  }

  let added = true;
  while (added && ordered.length < 6) {
    added = false;
    for (const bucket of BUCKET_ORDER) {
      const next = buckets[bucket].shift();
      if (next) {
        ordered.push(next);
        added = true;
        if (ordered.length >= 6) break;
      }
    }
  }

  return Array.from({ length: 6 }, (_, index): SelectedGarmentSlot => {
    const selected = ordered[index];
    if (selected) {
      return {
        key: `slot-${index}`,
        uri: selected.uri,
        bucket: selected.bucket,
        isAnchor: selected.isAnchor,
        fallbackIndex: index,
      };
    }
    return {
      key: `slot-${index}`,
      uri: '',
      bucket: FALLBACK_BUCKETS[index],
      isAnchor: false,
      fallbackIndex: index,
    };
  });
}

function clampPoseToStage(
  pose: CardTargetPose,
  width: number,
  height: number,
  cardW: number,
  cardH: number,
): CardTargetPose {
  const halfW = (cardW * pose.scale) / 2;
  const halfH = (cardH * pose.scale) / 2;
  const minX = halfW + 4;
  const maxX = width - halfW - 4;
  const minY = halfH + 4;
  const maxY = height - halfH - 4;

  const clampedX = minX <= maxX ? Math.min(maxX, Math.max(minX, pose.x)) : width / 2;
  const clampedY = minY <= maxY ? Math.min(maxY, Math.max(minY, pose.y)) : height / 2;

  return {
    ...pose,
    x: clampedX,
    y: clampedY,
  };
}

function clampSixPoses(
  poses: SixCardPoses,
  width: number,
  height: number,
  cardW: number,
  cardH: number,
): SixCardPoses {
  return poses.map((pose) => clampPoseToStage(pose, width, height, cardW, cardH)) as unknown as SixCardPoses;
}

/** Computes stage geometry and clamped card target poses across all 3 choreography acts. */
export function computeChoreographyLayout(
  stageWidth: number,
  stageHeight: number,
): ChoreographyStageLayout {
  const width = Math.max(240, Number.isFinite(stageWidth) ? stageWidth : 375);
  const height = Math.max(220, Number.isFinite(stageHeight) ? stageHeight : 460);
  const cx = width / 2;
  const cy = height / 2;
  const minDim = Math.min(width, height);

  const cardW = Math.round(Math.max(50, Math.min(72, minDim * 0.185)));
  const cardH = Math.round(cardW * 1.22);
  const orbitRadius = Math.max(
    76,
    Math.min(width / 2 - cardW / 2 - 16, height / 2 - cardH / 2 - 16, 136),
  );

  // Act 2: 2x2 Studio Look Board + left/right waiting wings
  const cellGapX = Math.max(12, Math.round(cardW * 0.24));
  const cellGapY = Math.max(12, Math.round(cardH * 0.20));
  const boardScale = Math.min(
    1.06,
    (height - 28) / (cardH * 2 + cellGapY + 28),
    (width - 28) / (cardW * 2 + cellGapX + 28),
  );
  const effW = cardW * boardScale;
  const effH = cardH * boardScale;
  const boardWidth = Math.round(effW * 2 + cellGapX + 28);
  const boardHeight = Math.round(effH * 2 + cellGapY + 28);

  const qxLeft = cx - (effW + cellGapX) / 2;
  const qxRight = cx + (effW + cellGapX) / 2;
  const qyTop = cy - (effH + cellGapY) / 2;
  const qyBottom = cy + (effH + cellGapY) / 2;

  const wingScale = 0.72;
  const wingOffsetX = Math.min(
    width / 2 - (cardW * wingScale) / 2 - 10,
    boardWidth / 2 + (cardW * wingScale) / 2 + 12,
  );

  const leftWing: CardTargetPose = {
    x: cx - wingOffsetX,
    y: cy + 6,
    scale: wingScale,
    rotateDeg: -6,
    opacity: 0.36,
    zIndex: 2,
    showSeal: false,
    highlight: false,
  };
  const rightWing: CardTargetPose = {
    x: cx + wingOffsetX,
    y: cy - 6,
    scale: wingScale,
    rotateDeg: 6,
    opacity: 0.36,
    zIndex: 2,
    showSeal: false,
    highlight: false,
  };

  const makeBoardPose = (x: number, y: number): CardTargetPose => ({
    x,
    y,
    scale: boardScale,
    rotateDeg: 0,
    opacity: 1,
    zIndex: 10,
    showSeal: false,
    highlight: true,
  });

  const q0 = makeBoardPose(qxLeft, qyTop);
  const q1 = makeBoardPose(qxRight, qyTop);
  const q2 = makeBoardPose(qxLeft, qyBottom);
  const q3 = makeBoardPose(qxRight, qyBottom);

  const critiquePoses = clampSixPoses(
    [q0, q1, q2, q3, rightWing, leftWing],
    width,
    height,
    cardW,
    cardH,
  );

  const swappedCard4: CardTargetPose = {
    x: qxRight,
    y: qyTop,
    scale: boardScale * 1.03,
    rotateDeg: 0,
    opacity: 1,
    zIndex: 12,
    showSeal: false,
    highlight: true,
  };
  const swappedCard1: CardTargetPose = {
    x: cx + wingOffsetX,
    y: cy - 6,
    scale: wingScale,
    rotateDeg: 8,
    opacity: 0.34,
    zIndex: 2,
    showSeal: false,
    highlight: false,
  };

  const critiqueSwappedPoses = clampSixPoses(
    [q0, swappedCard1, q2, q3, swappedCard4, leftWing],
    width,
    height,
    cardW,
    cardH,
  );

  // Act 3: 3-Look Editorial Fan
  const fanScaleHero = Math.min(1.12, (height - 40) / (cardH * 1.35));
  const fanScaleSide = fanScaleHero * 0.88;
  const fanSpreadX = Math.min(width / 2 - (cardW * fanScaleSide) / 2 - 20, cardW * 1.42);

  const buildFanForFocus = (focusedLook: 0 | 1 | 2): SixCardPoses => {
    const poses = new Array<CardTargetPose>(6);
    for (let look = 0; look < 3; look++) {
      const [frontIdx, companionIdx] = FAN_LOOK_CARD_PAIRS[look];
      const baseFrontScale = look === 1 ? fanScaleHero : fanScaleSide;
      const isFocused = look === focusedLook;
      const frontScale = isFocused ? baseFrontScale * 1.05 : baseFrontScale;
      const baseX = look === 0 ? cx - fanSpreadX : look === 1 ? cx : cx + fanSpreadX;
      const baseY = (look === 1 ? cy - 8 : cy + 12) - (isFocused ? 8 : 0);
      const baseRot = look === 0 ? -8 : look === 1 ? 0 : 8;
      const frontZ = isFocused ? 20 : look === 1 ? 14 : 10;

      poses[frontIdx] = {
        x: baseX,
        y: baseY,
        scale: frontScale,
        rotateDeg: baseRot,
        opacity: 1,
        zIndex: frontZ,
        showSeal: true,
        highlight: isFocused,
      };
      poses[companionIdx] = {
        x: baseX + (look === 0 ? -10 : 10),
        y: baseY - 10,
        scale: frontScale * 0.88,
        rotateDeg: baseRot + (look === 0 ? -5 : 5),
        opacity: 0.78,
        zIndex: frontZ - 2,
        showSeal: false,
        highlight: false,
      };
    }

    return clampSixPoses(
      poses as unknown as SixCardPoses,
      width,
      height,
      cardW,
      cardH,
    );
  };

  const fanPosesByFocus: ChoreographyStageLayout['fanPosesByFocus'] = [
    buildFanForFocus(0),
    buildFanForFocus(1),
    buildFanForFocus(2),
  ];

  return {
    width,
    height,
    cx,
    cy,
    cardW,
    cardH,
    orbitRadius,
    orbitBaseAnglesDeg: ORBIT_BASE_ANGLES_DEG,
    boardWidth,
    boardHeight,
    critiquePoses,
    critiqueSwappedPoses,
    fanPosesByFocus,
  };
}
