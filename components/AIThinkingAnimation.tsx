import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { LayoutChangeEvent, StyleProp, StyleSheet, View } from 'react-native';
import Animated, {
  Easing,
  cancelAnimation,
  interpolateColor,
  useAnimatedStyle,
  useReducedMotion,
  useSharedValue,
  withDelay,
  withRepeat,
  withSequence,
  withSpring,
  withTiming,
  type SharedValue,
} from 'react-native-reanimated';
import { Ionicons } from '@expo/vector-icons';
import { LinearGradient } from 'expo-linear-gradient';
import type { ImageStyle } from 'expo-image';
import { useTranslation } from 'react-i18next';
import { ExpoImage as Image } from '../src/components/MediaImage';
import { productImageLoadSource, useProductImageRetry } from '../src/components/ProductImageFallback';
import {
  ATELIER_STAGE_THEMES,
  buildContextRibbon,
  buildRunwayRows,
  buildStage2Lookboards,
  formatPoolLabel,
  isVisualCriticStage,
  resolveAnchorSlot,
  resolveAtelierTimings,
  resolveStagePreviewPhotos,
  resolveStylePaletteSwatches,
  type AtelierAnchorInput,
  type AtelierStageIndex,
  type GarmentSlotId,
  type ResolvedOutfitPreview,
  type ResolvedOutfitPreviewItem,
  type RunwayCardItem,
  type Stage2Lookboard,
} from '../src/utils/thinkingArchitecture';
import { ScaledText } from './ui/ScaledText';

export interface ClothingItem {
  id: string;
  image: string;
  name?: string;
  type?: string;
  category?: string;
  macroCategory?: string;
  isAnchor?: boolean;
}

export interface AIThinkingAnimationProps {
  styleName?: string;
  clothingItems?: ClothingItem[];
  source?: 'wardrobe' | 'shop';
  occasionLabel?: string;
  sourceLabel?: string;
  promptPreview?: string;
  promptText?: string;
  poolCount?: number;
  poolHasMore?: boolean;
  sourceMode?: string;
  weather?: { temp?: number; condition?: string } | unknown;
  budgetLabel?: string;
  anchorItem?: AtelierAnchorInput | null;
  engine?: string;
  nvidiaVisual?: boolean;
  topInset?: number;
  resolvedOutfits?: ResolvedOutfitPreview[];
}

const SLOTS: readonly GarmentSlotId[] = ['top', 'outerwear', 'bottom', 'shoes'];
const STAGE_CARRIAGE_MS = 640;
const STAGE_EXIT_HOLD_MS = 680;
const CARRIAGE_EASE = Easing.bezier(0.22, 1, 0.36, 1);

// Stage 1 Dual Runway dimensions
const RUNWAY_CARD_W = 76;
const RUNWAY_CARD_H = 92;
const RUNWAY_CARD_GAP = 10;
const RUNWAY_STEP = RUNWAY_CARD_W + RUNWAY_CARD_GAP;
const RUNWAY_ROW_COUNT = 8;
const RUNWAY_LOOP_WIDTH = RUNWAY_ROW_COUNT * RUNWAY_STEP;
const LENS_WIDTH = 96;
const LENS_RADIUS = 72;

// Stage 2 Lookboard Conveyor dimensions
const STAGE2_CARD_W = 196;
const STAGE2_CARD_H = 224;
const STAGE2_CARD_GAP = 16;
const STAGE2_STEP = STAGE2_CARD_W + STAGE2_CARD_GAP;
const STAGE2_APERTURE_W = 214;
const STAGE2_APERTURE_H = 238;
const SCANNER_HEIGHT = 48;

// Stage 3 Editorial Showcase dimensions
const STAGE3_CARD_W = 204;
const STAGE3_CARD_H = 226;
const STAGE3_CARD_GAP = 18;
const STAGE3_STEP = STAGE3_CARD_W + STAGE3_CARD_GAP;
const STAGE3_APERTURE_W = 220;
const STAGE3_APERTURE_H = 240;

const SHIMMER_BEAM_WIDTH = 92;
const CARD_SPRING = { damping: 18, stiffness: 155, mass: 0.9 } as const;

const SLOT_PLACEHOLDERS: Record<GarmentSlotId, readonly number[]> = {
  top: [
    require('../assets/images/basic_white_tshirt.png'),
    require('../assets/images/basic_polo_navy.png'),
    require('../assets/images/basic_polo_brown.png'),
    require('../assets/images/basic_polo_argyle.png'),
  ],
  outerwear: [
    require('../assets/images/basic_cardigan.png'),
    require('../assets/images/basic_sweater.png'),
    require('../assets/images/basic_zip_hoodie.png'),
  ],
  bottom: [
    require('../assets/images/basic_white_trousers.png'),
    require('../assets/images/basic_brown_pants.png'),
  ],
  shoes: [
    require('../assets/images/basic_brown_loafers.png'),
    require('../assets/images/basic_grey_loafers.png'),
  ],
};

function centeredConveyorX(stageWidth: number, index: number, cardW: number, step: number): number {
  return stageWidth / 2 - (index * step + cardW / 2);
}

function prefetchHeaderAware(rawUris: Array<string | null | undefined>): void {
  const uniqueHttp = Array.from(
    new Set(
      rawUris.filter(
        (uri): uri is string => typeof uri === 'string' && /^https?:\/\//i.test(uri),
      ),
    ),
  ).slice(0, 24);
  if (uniqueHttp.length === 0 || typeof Image?.prefetch !== 'function') return;

  const headerUris: string[] = [];
  const plainUris: string[] = [];
  for (const uri of uniqueHttp) {
    const src = productImageLoadSource(uri);
    if (src.headers) {
      headerUris.push(uri);
    } else {
      plainUris.push(uri);
    }
  }
  if (headerUris.length > 0) {
    Promise.resolve(
      Image.prefetch(headerUris, {
        cachePolicy: 'memory-disk',
        headers: { Accept: 'image/jpeg' },
      }),
    ).catch(() => undefined);
  }
  if (plainUris.length > 0) {
    Promise.resolve(Image.prefetch(plainUris, 'memory-disk')).catch(() => undefined);
  }
}

const GarmentPhotoImage = React.memo(function GarmentPhotoImage({
  uri,
  slot,
  variantIndex = 0,
  style,
  testID,
}: {
  uri: string | null | undefined;
  slot: GarmentSlotId;
  variantIndex?: number;
  style?: StyleProp<ImageStyle>;
  testID?: string;
}) {
  const placeholders = SLOT_PLACEHOLDERS[slot];
  const fallbackAsset = placeholders[variantIndex % placeholders.length] ?? placeholders[0];
  const retry = useProductImageRetry(uri, 4500);
  const loadSource = useMemo(
    () => (retry.activeUri ? productImageLoadSource(retry.activeUri) : null),
    [retry.activeUri],
  );

  if (retry.phase === 'unavailable' || !loadSource) {
    return (
      <Image
        testID={testID}
        source={fallbackAsset}
        style={style}
        contentFit="contain"
        recyclingKey={`${slot}-fallback-${variantIndex}`}
        transition={120}
      />
    );
  }

  return (
    <Image
      testID={testID}
      source={loadSource}
      placeholder={fallbackAsset}
      placeholderContentFit="contain"
      style={style}
      contentFit="contain"
      cachePolicy="memory-disk"
      recyclingKey={retry.activeUri}
      transition={180}
      onLoad={retry.onImageLoad}
      onError={retry.onImageError}
    />
  );
});

const DirectionalStageLayer = React.memo(function DirectionalStageLayer({
  mode,
  animateEnter,
  stageWidth,
  reducedMotion,
  testID,
  children,
}: {
  mode: 'active' | 'exiting';
  animateEnter: boolean;
  stageWidth: number;
  reducedMotion: boolean;
  testID?: string;
  children: React.ReactNode;
}) {
  const shouldAnimateEnter = animateEnter && !reducedMotion;
  const tx = useSharedValue(mode === 'active' && shouldAnimateEnter ? stageWidth : 0);
  const opacity = useSharedValue(mode === 'active' && shouldAnimateEnter ? 0 : 1);
  const scale = useSharedValue(mode === 'active' && shouldAnimateEnter ? 0.95 : 1);
  const enteredRef = useRef(!shouldAnimateEnter);

  useEffect(() => {
    if (reducedMotion) {
      cancelAnimation(tx);
      cancelAnimation(opacity);
      cancelAnimation(scale);
      tx.value = 0;
      opacity.value = mode === 'active' ? 1 : 0;
      scale.value = 1;
      return;
    }

    if (mode === 'active') {
      if (!enteredRef.current) {
        enteredRef.current = true;
        tx.value = stageWidth;
        opacity.value = 0;
        scale.value = 0.95;
        tx.value = withTiming(0, { duration: STAGE_CARRIAGE_MS, easing: CARRIAGE_EASE });
        opacity.value = withTiming(1, { duration: STAGE_CARRIAGE_MS, easing: CARRIAGE_EASE });
        scale.value = withTiming(1, { duration: STAGE_CARRIAGE_MS, easing: CARRIAGE_EASE });
      }
    } else {
      tx.value = withTiming(-stageWidth, { duration: STAGE_CARRIAGE_MS, easing: CARRIAGE_EASE });
      opacity.value = withTiming(0, { duration: STAGE_CARRIAGE_MS, easing: CARRIAGE_EASE });
      scale.value = withTiming(0.94, { duration: STAGE_CARRIAGE_MS, easing: CARRIAGE_EASE });
    }

    return () => {
      cancelAnimation(tx);
      cancelAnimation(opacity);
      cancelAnimation(scale);
    };
  }, [mode, opacity, reducedMotion, scale, stageWidth, tx]);

  const layerStyle = useAnimatedStyle(() => ({
    opacity: opacity.value,
    transform: [{ translateX: tx.value }, { scale: scale.value }],
  }));

  return (
    <Animated.View
      testID={mode === 'active' ? testID : undefined}
      pointerEvents={mode === 'exiting' ? 'none' : 'auto'}
      style={[styles.stageCarriageLayer, layerStyle]}
    >
      {children}
    </Animated.View>
  );
});

const ConnectorBar = React.memo(function ConnectorBar({
  completed,
  activeAccent,
  reducedMotion,
}: {
  completed: boolean;
  activeAccent: string;
  reducedMotion: boolean;
}) {
  const [barW, setBarW] = useState(18);
  const fill = useSharedValue(completed ? 1 : 0);

  useEffect(() => {
    const target = completed ? 1 : 0;
    fill.value = reducedMotion
      ? target
      : withTiming(target, { duration: 420, easing: Easing.out(Easing.cubic) });
    return () => cancelAnimation(fill);
  }, [completed, fill, reducedMotion]);

  const fillStyle = useAnimatedStyle(() => {
    const p = fill.value;
    return {
      opacity: p > 0 ? 1 : 0,
      transform: [
        { translateX: -(barW * (1 - p)) / 2 },
        { scaleX: p },
      ],
    };
  }, [barW]);

  const handleLayout = useCallback((event: LayoutChangeEvent) => {
    const w = event.nativeEvent.layout.width;
    if (w > 0) setBarW(w);
  }, []);

  return (
    <View style={styles.connectorTrack} onLayout={handleLayout}>
      <Animated.View
        style={[
          styles.connectorFill,
          { backgroundColor: activeAccent },
          fillStyle,
        ]}
      />
    </View>
  );
});

const RunwayCard = React.memo(function RunwayCard({
  card,
  stripIndex,
  marqueeX,
  stageWidth,
  reducedMotion,
}: {
  card: RunwayCardItem;
  stripIndex: number;
  marqueeX: SharedValue<number>;
  stageWidth: number;
  reducedMotion: boolean;
}) {
  const cardCenterX = stripIndex * RUNWAY_STEP + RUNWAY_CARD_W / 2;

  const cardStyle = useAnimatedStyle(() => {
    if (reducedMotion) {
      return {
        opacity: 0.92,
        borderColor: 'rgba(15, 23, 42, 0.09)',
        transform: [{ scale: 1 }],
      };
    }
    const screenCenterX = marqueeX.value + cardCenterX;
    const dist = Math.abs(screenCenterX - stageWidth / 2);
    const focus = Math.max(0, 1 - dist / LENS_RADIUS);
    return {
      opacity: 0.68 + focus * 0.32,
      borderColor: interpolateColor(
        focus,
        [0, 1],
        ['rgba(15, 23, 42, 0.08)', '#1D4ED8'],
      ),
      transform: [{ scale: 1 + focus * 0.09 }],
    };
  }, [cardCenterX, reducedMotion, stageWidth]);

  return (
    <Animated.View style={[styles.runwayCard, cardStyle]}>
      <View style={styles.runwayMat}>
        <GarmentPhotoImage
          uri={card.uri}
          slot={card.slot}
          variantIndex={card.fallbackVariant}
          style={styles.runwayCardImage}
        />
      </View>
    </Animated.View>
  );
});

const RunwayStrip = React.memo(function RunwayStrip({
  items,
  marqueeX,
  stageWidth,
  reducedMotion,
  rowKey,
}: {
  items: RunwayCardItem[];
  marqueeX: SharedValue<number>;
  stageWidth: number;
  reducedMotion: boolean;
  rowKey: string;
}) {
  const doubled = useMemo(() => [...items, ...items], [items]);

  const trackStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: marqueeX.value }],
  }));

  return (
    <View style={styles.runwayViewport}>
      <Animated.View style={[styles.runwayTrack, trackStyle]}>
        {doubled.map((card, idx) => (
          <RunwayCard
            key={`${rowKey}-${idx}-${card.id}`}
            card={card}
            stripIndex={idx}
            marqueeX={marqueeX}
            stageWidth={stageWidth}
            reducedMotion={reducedMotion}
          />
        ))}
      </Animated.View>
    </View>
  );
});

const AssemblyDockSlot = React.memo(function AssemblyDockSlot({
  slot,
  slotIndex,
  slotLabel,
  photoUri,
  swatchColor,
  isAnchor,
  exposeAnchorTestId,
  stage1SelectProgress,
  reducedMotion,
}: {
  slot: GarmentSlotId;
  slotIndex: number;
  slotLabel: string;
  photoUri: string | null;
  swatchColor: string;
  isAnchor: boolean;
  exposeAnchorTestId: boolean;
  stage1SelectProgress: SharedValue<number>;
  reducedMotion: boolean;
}) {
  const photoDropStyle = useAnimatedStyle(() => {
    const lockP =
      isAnchor || reducedMotion
        ? 1
        : Math.min(1, Math.max(0, (stage1SelectProgress.value - (slotIndex + 0.5)) / 0.5));
    return {
      opacity: lockP,
      transform: [
        { translateY: (1 - lockP) * -18 },
        { scale: 0.74 + lockP * 0.26 },
      ],
    };
  }, [isAnchor, reducedMotion, slotIndex]);

  const cardBorderStyle = useAnimatedStyle(() => {
    if (isAnchor) {
      return { borderColor: '#C99B4E' };
    }
    const lockP = reducedMotion
      ? 1
      : Math.min(1, Math.max(0, (stage1SelectProgress.value - (slotIndex + 0.5)) / 0.5));
    return {
      borderColor: interpolateColor(lockP, [0, 1], ['rgba(15, 23, 42, 0.10)', '#1D4ED8']),
    };
  }, [isAnchor, reducedMotion, slotIndex]);

  const badgeStyle = useAnimatedStyle(() => {
    const lockP =
      isAnchor || reducedMotion
        ? 1
        : Math.min(1, Math.max(0, (stage1SelectProgress.value - (slotIndex + 0.75)) / 0.25));
    return {
      opacity: lockP,
      transform: [{ scale: 0.5 + lockP * 0.5 }],
    };
  }, [isAnchor, reducedMotion, slotIndex]);

  return (
    <Animated.View
      testID={exposeAnchorTestId ? 'aiThinkingAnchorTile' : undefined}
      style={[styles.dockSlotCard, cardBorderStyle]}
    >
      <View style={styles.dockSlotMat}>
        <Animated.View style={[styles.dockSlotPhotoWrap, photoDropStyle]}>
          <GarmentPhotoImage
            uri={photoUri}
            slot={slot}
            variantIndex={slotIndex}
            style={styles.dockSlotImage}
          />
        </Animated.View>

        <Animated.View
          style={[
            styles.dockBadge,
            isAnchor ? styles.dockBadgeAnchor : styles.dockBadgePicked,
            badgeStyle,
          ]}
        >
          <Ionicons
            name={isAnchor ? 'lock-closed' : 'checkmark'}
            size={8}
            color="#FFFFFF"
          />
        </Animated.View>
      </View>

      <View style={styles.dockLabelRow}>
        <View style={[styles.dockSwatchDot, { backgroundColor: swatchColor }]} />
        <ScaledText style={styles.dockSlotLabel} numberOfLines={1}>
          {slotLabel}
        </ScaledText>
      </View>
    </Animated.View>
  );
});

const HarmonyLinkLine = React.memo(function HarmonyLinkLine({
  linkIndex,
  stage1SelectProgress,
  reducedMotion,
}: {
  linkIndex: number;
  stage1SelectProgress: SharedValue<number>;
  reducedMotion: boolean;
}) {
  const lineW = 12;
  const fillStyle = useAnimatedStyle(() => {
    const p = reducedMotion
      ? 1
      : Math.min(1, Math.max(0, (stage1SelectProgress.value - (linkIndex + 1.2)) / 0.4));
    return {
      opacity: p > 0 ? 1 : 0,
      transform: [
        { translateX: -(lineW * (1 - p)) / 2 },
        { scaleX: p },
      ],
    };
  }, [linkIndex, reducedMotion]);

  return (
    <View style={styles.harmonyLinkTrack}>
      <Animated.View style={[styles.harmonyLinkFill, fillStyle]} />
    </View>
  );
});

const DirectionPill = React.memo(function DirectionPill({
  label,
  index,
  accent,
  dirPhase,
  reducedMotion,
}: {
  label: string;
  index: number;
  accent: string;
  dirPhase: SharedValue<number>;
  reducedMotion: boolean;
}) {
  const pillStyle = useAnimatedStyle(() => {
    const dist = reducedMotion
      ? index === 0
        ? 0
        : 1
      : Math.min(
          Math.abs(dirPhase.value - index),
          Math.abs(dirPhase.value - index - 3),
          Math.abs(dirPhase.value - index + 3),
        );
    const focus = Math.max(0, 1 - dist);
    return {
      backgroundColor: interpolateColor(
        focus,
        [0, 1],
        ['rgba(255, 255, 255, 0.88)', 'rgba(255, 255, 255, 0.99)'],
      ),
      borderColor: interpolateColor(focus, [0, 1], ['rgba(15, 23, 42, 0.08)', accent]),
      transform: [{ scale: 1 + focus * 0.03 }],
    };
  }, [accent, index, reducedMotion]);

  const dotStyle = useAnimatedStyle(() => {
    const dist = reducedMotion
      ? index === 0
        ? 0
        : 1
      : Math.min(
          Math.abs(dirPhase.value - index),
          Math.abs(dirPhase.value - index - 3),
          Math.abs(dirPhase.value - index + 3),
        );
    const focus = Math.max(0, 1 - dist);
    return {
      backgroundColor: interpolateColor(focus, [0, 1], ['#94A3B8', accent]),
      transform: [{ scale: 0.9 + focus * 0.2 }],
    };
  }, [accent, index, reducedMotion]);

  return (
    <Animated.View style={[styles.directionPill, pillStyle]}>
      <Animated.View style={[styles.directionPillDot, dotStyle]} />
      <ScaledText style={styles.directionPillText} numberOfLines={1}>
        {label}
      </ScaledText>
    </Animated.View>
  );
});

const Stage2SlotCell = React.memo(function Stage2SlotCell({
  slot,
  slotLabel,
  photoUri,
  swapReplacementUri,
  isAnchor,
  exposeAnchorTestId,
  isSwapTarget,
  swapTriggered,
  exposeSwapTestIds,
  variantIndex,
  reducedMotion,
}: {
  slot: GarmentSlotId;
  slotLabel: string;
  photoUri: string | null;
  swapReplacementUri: string | null;
  isAnchor: boolean;
  exposeAnchorTestId: boolean;
  isSwapTarget: boolean;
  swapTriggered: boolean;
  exposeSwapTestIds: boolean;
  variantIndex: number;
  reducedMotion: boolean;
}) {
  const swapProgress = useSharedValue(isSwapTarget && swapTriggered ? 1 : 0);
  const clashNudge = useSharedValue(0);

  useEffect(() => {
    const target = isSwapTarget && swapTriggered ? 1 : 0;
    if (reducedMotion) {
      cancelAnimation(swapProgress);
      swapProgress.value = target;
      return;
    }
    swapProgress.value =
      target === 1 ? withSpring(1, CARD_SPRING) : withTiming(0, { duration: 220 });
    return () => cancelAnimation(swapProgress);
  }, [isSwapTarget, swapTriggered, swapProgress, reducedMotion]);

  useEffect(() => {
    if (reducedMotion || !isSwapTarget || swapTriggered) {
      cancelAnimation(clashNudge);
      clashNudge.value = 0;
      return;
    }
    clashNudge.value = withRepeat(
      withSequence(
        withTiming(-2.5, { duration: 220, easing: Easing.inOut(Easing.sin) }),
        withTiming(2.5, { duration: 220, easing: Easing.inOut(Easing.sin) }),
        withTiming(0, { duration: 220, easing: Easing.inOut(Easing.sin) }),
      ),
      -1,
      false,
    );
    return () => cancelAnimation(clashNudge);
  }, [clashNudge, isSwapTarget, reducedMotion, swapTriggered]);

  const slotNudgeStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: clashNudge.value }],
  }));

  const outgoingStyle = useAnimatedStyle(() => ({
    opacity: 1 - swapProgress.value,
    transform: [
      { translateX: -swapProgress.value * 10 },
      { translateY: -swapProgress.value * 12 },
      { rotate: `${-swapProgress.value * 10}deg` },
      { scale: 1 - swapProgress.value * 0.22 },
    ],
  }));

  const incomingStyle = useAnimatedStyle(() => ({
    opacity: swapProgress.value,
    transform: [
      { translateX: (1 - swapProgress.value) * 10 },
      { translateY: (1 - swapProgress.value) * 12 },
      { scale: 0.86 + swapProgress.value * 0.14 },
    ],
  }));

  const isWarnState = isSwapTarget && !swapTriggered;
  const isVerifiedState = !isAnchor && (!isSwapTarget || swapTriggered);

  return (
    <Animated.View
      testID={exposeAnchorTestId ? 'aiThinkingAnchorTile' : undefined}
      style={[
        styles.lookboardSlot,
        isAnchor && styles.lookboardSlotAnchor,
        isWarnState && styles.lookboardSlotWarn,
        isSwapTarget && swapTriggered && styles.lookboardSlotSwapped,
        slotNudgeStyle,
      ]}
    >
      <View style={styles.lookboardPhotoWrap}>
        {isSwapTarget ? (
          <>
            <Animated.View
              testID={exposeSwapTestIds ? 'aiThinkingSwapOutgoing' : undefined}
              style={[StyleSheet.absoluteFill, styles.lookboardLayer, outgoingStyle]}
            >
              <GarmentPhotoImage
                uri={photoUri}
                slot={slot}
                variantIndex={variantIndex}
                style={styles.lookboardImage}
              />
            </Animated.View>
            <Animated.View
              testID={exposeSwapTestIds ? 'aiThinkingSwapIncoming' : undefined}
              style={[StyleSheet.absoluteFill, styles.lookboardLayer, incomingStyle]}
            >
              <GarmentPhotoImage
                uri={swapReplacementUri}
                slot={slot}
                variantIndex={variantIndex + 1}
                style={styles.lookboardImage}
              />
            </Animated.View>
          </>
        ) : (
          <GarmentPhotoImage
            uri={photoUri}
            slot={slot}
            variantIndex={variantIndex}
            style={styles.lookboardImage}
          />
        )}

        {isAnchor && (
          <View style={styles.anchorLockBadge}>
            <Ionicons name="lock-closed" size={8} color="#FFFFFF" />
          </View>
        )}

        {isWarnState && (
          <View style={styles.clashAlertBadge}>
            <Ionicons name="alert" size={9} color="#FFFFFF" />
          </View>
        )}

        {isSwapTarget && swapTriggered && exposeSwapTestIds && (
          <View testID="aiThinkingSwapBadge" style={styles.swapBadge}>
            <Ionicons name="swap-horizontal" size={10} color="#FFFFFF" />
          </View>
        )}

        {isVerifiedState && !(isSwapTarget && swapTriggered && exposeSwapTestIds) && (
          <View style={styles.slotVerifiedBadge}>
            <Ionicons name="checkmark" size={8} color="#FFFFFF" />
          </View>
        )}
      </View>

      <ScaledText style={styles.lookboardSlotLabel} numberOfLines={1}>
        {slotLabel}
      </ScaledText>
    </Animated.View>
  );
});

const Stage2LookboardCard = React.memo(function Stage2LookboardCard({
  board,
  index,
  slotLabels,
  anchorSlot,
  visualCritic,
  swapTriggered,
  exposeActiveTestIds,
  stage2X,
  stageWidth,
  reducedMotion,
  lookChipTitle,
  statusLabel,
}: {
  board: Stage2Lookboard;
  index: number;
  slotLabels: Record<GarmentSlotId, string>;
  anchorSlot: GarmentSlotId | null;
  visualCritic: boolean;
  swapTriggered: boolean;
  exposeActiveTestIds: boolean;
  stage2X: SharedValue<number>;
  stageWidth: number;
  reducedMotion: boolean;
  lookChipTitle: string;
  statusLabel: string;
}) {
  const cardCenterX = index * STAGE2_STEP + STAGE2_CARD_W / 2;

  const cardStyle = useAnimatedStyle(() => {
    const dist = reducedMotion
      ? index === 1
        ? 0
        : STAGE2_STEP
      : Math.abs(stage2X.value + cardCenterX - stageWidth / 2);
    const focus = Math.max(0, 1 - dist / (STAGE2_STEP * 0.72));
    return {
      opacity: 0.45 + focus * 0.55,
      borderColor: interpolateColor(focus, [0, 1], ['rgba(15, 23, 42, 0.08)', '#4F46E5']),
      transform: [{ scale: 0.88 + focus * 0.16 }],
    };
  }, [cardCenterX, index, reducedMotion, stageWidth]);

  const isAmberHeader = board.isSwapLook && visualCritic && !swapTriggered;

  return (
    <Animated.View style={[styles.stage2Card, cardStyle]}>
      <View style={styles.stage2CardHeader}>
        <ScaledText style={styles.stage2CardTitle} numberOfLines={1}>
          {lookChipTitle}
        </ScaledText>
        <View
          style={[
            styles.stage2VerdictPill,
            isAmberHeader ? styles.stage2VerdictWarn : styles.stage2VerdictOk,
          ]}
        >
          <ScaledText
            style={[
              styles.stage2VerdictText,
              { color: isAmberHeader ? '#B45309' : '#047857' },
            ]}
            numberOfLines={1}
          >
            {statusLabel}
          </ScaledText>
        </View>
      </View>

      <View style={styles.stage2Grid}>
        {SLOTS.map((slot) => {
          const isAnchor = anchorSlot === slot;
          const isSwapTarget = board.isSwapLook && visualCritic && slot === board.swapSlot;
          return (
            <Stage2SlotCell
              key={slot}
              slot={slot}
              slotLabel={slotLabels[slot]}
              photoUri={board.items[slot]}
              swapReplacementUri={board.swapReplacementUri}
              isAnchor={isAnchor}
              exposeAnchorTestId={exposeActiveTestIds && isAnchor && board.isSwapLook}
              isSwapTarget={isSwapTarget}
              swapTriggered={swapTriggered}
              exposeSwapTestIds={exposeActiveTestIds && isSwapTarget}
              variantIndex={index}
              reducedMotion={reducedMotion}
            />
          );
        })}
      </View>
    </Animated.View>
  );
});

const DecisionChip = React.memo(function DecisionChip({
  label,
  isClashPending,
  settled,
  reducedMotion,
}: {
  label: string;
  isClashPending: boolean;
  settled: boolean;
  reducedMotion: boolean;
}) {
  const stateProgress = useSharedValue(isClashPending ? 0 : settled ? 1 : 0.5);

  useEffect(() => {
    const target = isClashPending ? 0 : settled ? 1 : 0.5;
    if (reducedMotion) {
      cancelAnimation(stateProgress);
      stateProgress.value = target;
      return;
    }
    stateProgress.value = withTiming(target, { duration: 420, easing: Easing.out(Easing.cubic) });
    return () => cancelAnimation(stateProgress);
  }, [isClashPending, reducedMotion, settled, stateProgress]);

  const pillStyle = useAnimatedStyle(() => {
    if (isClashPending) {
      return { borderColor: '#D97706' };
    }
    return {
      borderColor: interpolateColor(
        stateProgress.value,
        [0, 1],
        ['rgba(15, 23, 42, 0.08)', 'rgba(5, 150, 105, 0.34)'],
      ),
    };
  }, [isClashPending]);

  const dotStyle = useAnimatedStyle(() => {
    if (isClashPending) {
      return { backgroundColor: '#D97706' };
    }
    return {
      backgroundColor: interpolateColor(stateProgress.value, [0, 1], ['#4F46E5', '#059669']),
    };
  }, [isClashPending]);

  return (
    <Animated.View style={[styles.decisionMicroPill, pillStyle]}>
      {settled && !isClashPending ? (
        <View style={styles.decisionMicroCheck}>
          <Ionicons name="checkmark" size={8} color="#FFFFFF" />
        </View>
      ) : (
        <Animated.View style={[styles.decisionMicroDot, dotStyle]} />
      )}
      <ScaledText style={styles.decisionMicroLabel} numberOfLines={1}>
        {label}
      </ScaledText>
    </Animated.View>
  );
});

const Stage3ScoreGauge = React.memo(function Stage3ScoreGauge({
  gaugeIndex,
  cardCenterX,
  editorScrollX,
  stageWidth,
  reducedMotion,
}: {
  gaugeIndex: number;
  cardCenterX: number;
  editorScrollX: SharedValue<number>;
  stageWidth: number;
  reducedMotion: boolean;
}) {
  const [gaugeW, setGaugeW] = useState(52);

  const fillStyle = useAnimatedStyle(() => {
    const dist = reducedMotion
      ? 0
      : Math.abs(editorScrollX.value + cardCenterX - stageWidth / 2);
    const focus = Math.max(0, 1 - dist / (STAGE3_STEP * 0.72));
    const p = 0.25 + focus * (0.75 - gaugeIndex * 0.08);
    return {
      backgroundColor: interpolateColor(focus, [0, 1], ['#CBD5E1', gaugeIndex === 2 ? '#C99B4E' : '#059669']),
      transform: [
        { translateX: -(gaugeW * (1 - p)) / 2 },
        { scaleX: p },
      ],
    };
  }, [cardCenterX, gaugeIndex, gaugeW, reducedMotion, stageWidth]);

  const handleLayout = useCallback((event: LayoutChangeEvent) => {
    const w = event.nativeEvent.layout.width;
    if (w > 0) setGaugeW(w);
  }, []);

  return (
    <View style={styles.stage3GaugeTrack} onLayout={handleLayout}>
      <Animated.View style={[styles.stage3GaugeFill, fillStyle]} />
    </View>
  );
});

const Stage3ShowcaseCard = React.memo(function Stage3ShowcaseCard({
  lookIndex,
  romanNumeral,
  roleLabel,
  curatedLabel,
  lookSlots,
  editorScrollX,
  stageWidth,
  reducedMotion,
}: {
  lookIndex: 0 | 1 | 2;
  romanNumeral: string;
  roleLabel: string;
  curatedLabel: string;
  lookSlots: Record<GarmentSlotId, string | null>;
  editorScrollX: SharedValue<number>;
  stageWidth: number;
  reducedMotion: boolean;
}) {
  const cardCenterX = lookIndex * STAGE3_STEP + STAGE3_CARD_W / 2;

  const cardStyle = useAnimatedStyle(() => {
    const dist = reducedMotion
      ? lookIndex === 1
        ? 0
        : STAGE3_STEP
      : Math.abs(editorScrollX.value + cardCenterX - stageWidth / 2);
    const focus = Math.max(0, 1 - dist / (STAGE3_STEP * 0.72));
    return {
      opacity: 0.45 + focus * 0.55,
      borderColor: interpolateColor(focus, [0, 1], ['rgba(15, 23, 42, 0.08)', '#059669']),
      transform: [{ scale: 0.88 + focus * 0.16 }],
    };
  }, [cardCenterX, lookIndex, reducedMotion, stageWidth]);

  const curatedPillStyle = useAnimatedStyle(() => {
    const dist = reducedMotion
      ? lookIndex === 1
        ? 0
        : STAGE3_STEP
      : Math.abs(editorScrollX.value + cardCenterX - stageWidth / 2);
    const focus = Math.max(0, 1 - dist / (STAGE3_STEP * 0.72));
    return {
      opacity: 0.35 + focus * 0.65,
      transform: [{ scale: 0.92 + focus * 0.08 }],
    };
  }, [cardCenterX, lookIndex, reducedMotion, stageWidth]);

  const sheenStyle = useAnimatedStyle(() => {
    if (reducedMotion) {
      return { opacity: 0 };
    }
    const dist = Math.abs(editorScrollX.value + cardCenterX - stageWidth / 2);
    const focus = Math.max(0, 1 - dist / (STAGE3_STEP * 0.72));
    return {
      opacity: focus * 0.4,
      transform: [{ translateX: -SHIMMER_BEAM_WIDTH + focus * (STAGE3_CARD_W + SHIMMER_BEAM_WIDTH) }],
    };
  }, [cardCenterX, reducedMotion, stageWidth]);

  return (
    <Animated.View style={[styles.stage3Card, cardStyle]}>
      <View style={styles.stage3CardHeader}>
        <View style={styles.stage3TitleGroup}>
          <ScaledText style={styles.stage3Roman}>{romanNumeral}</ScaledText>
          <ScaledText style={styles.stage3RoleLabel} numberOfLines={1}>
            {roleLabel}
          </ScaledText>
        </View>
        <Animated.View style={[styles.stage3CuratedPill, curatedPillStyle]}>
          <ScaledText style={styles.stage3CuratedText} numberOfLines={1}>
            {curatedLabel}
          </ScaledText>
        </Animated.View>
      </View>

      <View style={styles.stage3Grid}>
        {SLOTS.map((slot) => (
          <View key={slot} style={styles.stage3Cell}>
            <GarmentPhotoImage
              uri={lookSlots[slot]}
              slot={slot}
              variantIndex={lookIndex}
              style={styles.stage3Image}
            />
          </View>
        ))}
      </View>

      <View style={styles.stage3GaugeRow}>
        {[0, 1, 2].map((gIdx) => (
          <Stage3ScoreGauge
            key={gIdx}
            gaugeIndex={gIdx}
            cardCenterX={cardCenterX}
            editorScrollX={editorScrollX}
            stageWidth={stageWidth}
            reducedMotion={reducedMotion}
          />
        ))}
      </View>

      {!reducedMotion && (
        <Animated.View pointerEvents="none" style={[styles.shimmerOverlay, sheenStyle]}>
          <LinearGradient
            colors={['rgba(255,255,255,0)', 'rgba(5,150,105,0.16)', 'rgba(255,255,255,0)']}
            start={{ x: 0, y: 0 }}
            end={{ x: 1, y: 1 }}
            style={StyleSheet.absoluteFill}
          />
        </Animated.View>
      )}
    </Animated.View>
  );
});

const CuratedTrayBadge = React.memo(function CuratedTrayBadge({
  index,
  roman,
  stage3LockProgress,
  reducedMotion,
}: {
  index: number;
  roman: string;
  stage3LockProgress: SharedValue<number>;
  reducedMotion: boolean;
}) {
  const badgeStyle = useAnimatedStyle(() => {
    const lockP = reducedMotion
      ? 1
      : Math.min(1, Math.max(0, (stage3LockProgress.value - (index + 0.3)) / 0.5));
    return {
      borderColor: interpolateColor(lockP, [0, 1], ['rgba(15, 23, 42, 0.12)', '#059669']),
      backgroundColor: interpolateColor(
        lockP,
        [0, 1],
        ['rgba(255, 255, 255, 0.85)', 'rgba(5, 150, 105, 0.10)'],
      ),
      transform: [{ scale: 0.94 + lockP * 0.08 }],
    };
  }, [index, reducedMotion]);

  const checkStyle = useAnimatedStyle(() => {
    const lockP = reducedMotion
      ? 1
      : Math.min(1, Math.max(0, (stage3LockProgress.value - (index + 0.5)) / 0.35));
    return {
      opacity: lockP,
      transform: [{ scale: 0.5 + lockP * 0.5 }],
    };
  }, [index, reducedMotion]);

  return (
    <Animated.View style={[styles.curatedTrayBadge, badgeStyle]}>
      <ScaledText style={styles.curatedTrayRoman}>{roman}</ScaledText>
      <Animated.View style={[styles.curatedTrayCheck, checkStyle]}>
        <Ionicons name="checkmark" size={8} color="#FFFFFF" />
      </Animated.View>
    </Animated.View>
  );
});

const CuratedDiversityLine = React.memo(function CuratedDiversityLine({
  linkIndex,
  stage3LockProgress,
  reducedMotion,
}: {
  linkIndex: number;
  stage3LockProgress: SharedValue<number>;
  reducedMotion: boolean;
}) {
  const lineW = 20;
  const fillStyle = useAnimatedStyle(() => {
    const p = reducedMotion
      ? 1
      : Math.min(1, Math.max(0, (stage3LockProgress.value - (linkIndex + 0.8)) / 0.45));
    return {
      opacity: p > 0 ? 1 : 0,
      transform: [
        { translateX: -(lineW * (1 - p)) / 2 },
        { scaleX: p },
      ],
    };
  }, [linkIndex, reducedMotion]);

  return (
    <View style={styles.diversityLinkTrack}>
      <Animated.View style={[styles.diversityLinkFill, fillStyle]} />
    </View>
  );
});

const RevealCollageCell = React.memo(function RevealCollageCell({
  item,
  index,
}: {
  item: ResolvedOutfitPreviewItem;
  index: number;
}) {
  return (
    <View style={styles.revealCollageCell}>
      <GarmentPhotoImage
        uri={item.image}
        slot={item.slot}
        variantIndex={index}
        style={styles.revealCollageImage}
      />
    </View>
  );
});

const RevealOutfitCard = React.memo(function RevealOutfitCard({
  outfit,
  index,
  totalCount,
  reducedMotion,
}: {
  outfit: ResolvedOutfitPreview;
  index: number;
  totalCount: number;
  reducedMotion: boolean;
}) {
  const enter = useSharedValue(reducedMotion ? 1 : 0);
  const sealScale = useSharedValue(reducedMotion ? 1 : 0);

  useEffect(() => {
    if (reducedMotion) {
      cancelAnimation(enter);
      cancelAnimation(sealScale);
      enter.value = 1;
      sealScale.value = 1;
      return;
    }
    enter.value = withDelay(index * 110, withSpring(1, CARD_SPRING));
    sealScale.value = withDelay(260 + index * 110, withSpring(1, { damping: 12, stiffness: 210 }));
    return () => {
      cancelAnimation(enter);
      cancelAnimation(sealScale);
    };
  }, [enter, index, reducedMotion, sealScale]);

  const baseAngle =
    totalCount <= 1 ? 0 : totalCount === 2 ? (index === 0 ? -7 : 7) : index === 0 ? -10 : index === 2 ? 10 : 0;
  const baseOffsetY = totalCount === 3 && index !== 1 ? 10 : 0;

  const cardStyle = useAnimatedStyle(() => ({
    opacity: enter.value,
    transform: [
      { translateY: (1 - enter.value) * 22 + baseOffsetY },
      { rotate: `${baseAngle}deg` },
      { scale: 0.92 + enter.value * 0.08 },
    ],
  }), [baseAngle, baseOffsetY]);

  const sealStyle = useAnimatedStyle(() => ({
    transform: [{ scale: sealScale.value }],
    opacity: sealScale.value,
  }));

  const previewItems = outfit.items.slice(0, 4);

  return (
    <Animated.View testID={`aiThinkingLookCard-${index}`} style={[styles.revealCard, cardStyle]}>
      <View style={styles.revealCollageGrid}>
        {previewItems.map((item, cellIdx) => (
          <RevealCollageCell key={item.id || `${outfit.id}-${cellIdx}`} item={item} index={cellIdx} />
        ))}
      </View>
      <Animated.View testID={`aiThinkingRevealSeal-${index}`} style={[styles.revealSeal, sealStyle]}>
        <Ionicons name="checkmark" size={11} color="#FFFFFF" />
      </Animated.View>
    </Animated.View>
  );
});

export function AIThinkingAnimation({
  styleName,
  clothingItems,
  source,
  occasionLabel,
  sourceLabel,
  poolCount,
  poolHasMore,
  weather,
  budgetLabel,
  anchorItem,
  engine,
  nvidiaVisual,
  topInset = 0,
  resolvedOutfits,
}: AIThinkingAnimationProps) {
  const { t } = useTranslation();
  const reducedMotion = Boolean(useReducedMotion());

  const hasResolvedOutfits = (resolvedOutfits?.length ?? 0) > 0;
  const visualCritic = isVisualCriticStage(engine, nvidiaVisual);
  const timings = useMemo(() => resolveAtelierTimings(engine), [engine]);

  const [timedStage, setTimedStage] = useState<AtelierStageIndex>(0);
  const [exitingStage, setExitingStage] = useState<AtelierStageIndex | null>(null);
  const [swapTriggered, setSwapTriggered] = useState(false);
  const [stageWidth, setStageWidth] = useState(354);
  const [progressTrackW, setProgressTrackW] = useState(320);

  const hasTransitionedRef = useRef(false);

  const activeStage: AtelierStageIndex = hasResolvedOutfits ? 2 : timedStage;
  const isRevealStage = hasResolvedOutfits;
  const activeTheme = ATELIER_STAGE_THEMES[activeStage];

  if (activeStage !== 0 || isRevealStage) {
    hasTransitionedRef.current = true;
  }

  const effectiveAnchor = useMemo<AtelierAnchorInput | null>(() => {
    if (anchorItem) return anchorItem;
    const flagged = clothingItems?.find((item) => item?.isAnchor);
    return flagged
      ? {
          id: flagged.id,
          name: flagged.name,
          macroCategory: flagged.macroCategory,
          image: flagged.image,
        }
      : null;
  }, [anchorItem, clothingItems]);

  const resolvedAnchor = useMemo(() => resolveAnchorSlot(effectiveAnchor), [effectiveAnchor]);
  const previewPhotos = useMemo(
    () => resolveStagePreviewPhotos(clothingItems, effectiveAnchor),
    [clothingItems, effectiveAnchor],
  );
  const runwayRows = useMemo(
    () => buildRunwayRows(clothingItems, effectiveAnchor),
    [clothingItems, effectiveAnchor],
  );
  const stage2Lookboards = useMemo(
    () => buildStage2Lookboards(clothingItems, effectiveAnchor),
    [clothingItems, effectiveAnchor],
  );
  const paletteSwatches = useMemo(() => resolveStylePaletteSwatches(styleName), [styleName]);

  const weatherTemp =
    weather && typeof weather === 'object' && 'temp' in weather
      ? (weather as { temp?: number }).temp
      : undefined;

  const contextRibbon = useMemo(
    () =>
      buildContextRibbon({
        styleName,
        occasionLabel,
        weatherTemp,
        budgetLabel,
        sourceLabel:
          sourceLabel ||
          (source === 'shop'
            ? t('outfitMaker.newClothing', { defaultValue: 'New clothing' })
            : source === 'wardrobe'
              ? t('outfitMaker.fromWardrobe', { defaultValue: 'From wardrobe' })
              : undefined),
      }),
    [budgetLabel, occasionLabel, source, sourceLabel, styleName, t, weatherTemp],
  );

  const poolLabel = useMemo(
    () => formatPoolLabel(poolCount, poolHasMore, clothingItems?.length),
    [clothingItems?.length, poolCount, poolHasMore],
  );

  const funnelText = useMemo(() => {
    if (activeStage === 0) {
      return poolLabel
        ? t('aiThinking.funnelComposePool', {
            poolLabel,
            defaultValue: `Scanning ${poolLabel} pieces`,
          })
        : t('aiThinking.funnelComposeFallback', {
            defaultValue: 'Scanning style candidates',
          });
    }
    if (activeStage === 1) {
      return t('aiThinking.funnelCritique', {
        defaultValue: 'Shortlisted top matches · Inspecting',
      });
    }
    return t('aiThinking.funnelCurate', {
      defaultValue: 'Selecting 1–3 strongest looks',
    });
  }, [activeStage, poolLabel, t]);

  // Header-aware image warming for all stages and reveal cards.
  useEffect(() => {
    const runwayUris = [
      ...runwayRows.upperRow.map((card) => card.uri),
      ...runwayRows.lowerRow.map((card) => card.uri),
    ];
    const stage2Uris = stage2Lookboards.flatMap((board) => [
      ...SLOTS.map((slot) => board.items[slot]),
      board.swapReplacementUri,
    ]);
    const revealUris = (resolvedOutfits ?? []).flatMap((look) =>
      look.items.map((item) => item.image),
    );
    prefetchHeaderAware([
      ...previewPhotos.prefetchUris,
      ...runwayUris,
      ...stage2Uris,
      ...revealUris,
    ]);
  }, [previewPhotos.prefetchUris, resolvedOutfits, runwayRows, stage2Lookboards]);

  // Simultaneous stage carriage transition scheduling.
  useEffect(() => {
    if (hasResolvedOutfits) {
      setTimedStage(2);
      setExitingStage(null);
      setSwapTriggered(false);
      return;
    }

    setTimedStage(0);
    setExitingStage(null);
    setSwapTriggered(false);

    const exitTimers: ReturnType<typeof setTimeout>[] = [];

    const toStage2Timer = setTimeout(() => {
      if (!reducedMotion) {
        setExitingStage(0);
        exitTimers.push(setTimeout(() => setExitingStage(null), STAGE_EXIT_HOLD_MS));
      }
      setTimedStage(1);
    }, timings.toStage2Ms);

    const toStage3Timer = setTimeout(() => {
      if (!reducedMotion) {
        setExitingStage(1);
        exitTimers.push(setTimeout(() => setExitingStage(null), STAGE_EXIT_HOLD_MS));
      }
      setTimedStage(2);
    }, timings.toStage3Ms);

    return () => {
      clearTimeout(toStage2Timer);
      clearTimeout(toStage3Timer);
      for (const tId of exitTimers) clearTimeout(tId);
    };
  }, [engine, hasResolvedOutfits, reducedMotion, timings.toStage2Ms, timings.toStage3Ms]);

  // Surgical swap offset inside Stage 2 when Visual Critic is active.
  useEffect(() => {
    if (activeStage !== 1 || hasResolvedOutfits || !visualCritic || timings.swapOffsetMs === null) {
      setSwapTriggered(false);
      return;
    }
    const swapTimer = setTimeout(() => setSwapTriggered(true), timings.swapOffsetMs);
    return () => clearTimeout(swapTimer);
  }, [activeStage, hasResolvedOutfits, timings.swapOffsetMs, visualCritic]);

  // Shared GPU animation values cleanly stopped on unmount or reduced motion.
  const marqueeA = useSharedValue(0);
  const marqueeB = useSharedValue(-RUNWAY_LOOP_WIDTH);
  const dirPhase = useSharedValue(0);
  const stage1SelectProgress = useSharedValue(reducedMotion ? 4 : 0);
  const stage2X = useSharedValue(centeredConveyorX(stageWidth, 0, STAGE2_CARD_W, STAGE2_STEP));
  const scanY = useSharedValue(0);
  const editorScrollX = useSharedValue(centeredConveyorX(stageWidth, 1, STAGE3_CARD_W, STAGE3_STEP));
  const stage3LockProgress = useSharedValue(reducedMotion ? 3 : 0);
  const corePulse = useSharedValue(0);
  const completeProgress = useSharedValue(isRevealStage ? 1 : 0.34);

  // Stage 1 dual opposing runways, UI-thread direction phase, and 4-slot assembly dock progress.
  useEffect(() => {
    if (reducedMotion || (activeStage !== 0 && exitingStage !== 0) || hasResolvedOutfits) {
      cancelAnimation(marqueeA);
      cancelAnimation(marqueeB);
      cancelAnimation(dirPhase);
      cancelAnimation(stage1SelectProgress);
      marqueeA.value = 0;
      marqueeB.value = reducedMotion ? 0 : -RUNWAY_LOOP_WIDTH;
      dirPhase.value = 0;
      stage1SelectProgress.value = reducedMotion ? 4 : 0;
      return;
    }

    if (activeStage === 0) {
      marqueeA.value = 0;
      marqueeA.value = withRepeat(
        withTiming(-RUNWAY_LOOP_WIDTH, { duration: 15000, easing: Easing.linear }),
        -1,
        false,
      );

      marqueeB.value = -RUNWAY_LOOP_WIDTH;
      marqueeB.value = withRepeat(
        withTiming(0, { duration: 16500, easing: Easing.linear }),
        -1,
        false,
      );

      dirPhase.value = 0;
      dirPhase.value = withRepeat(
        withSequence(
          withTiming(0, { duration: 2200 }),
          withTiming(1, { duration: 400, easing: Easing.out(Easing.cubic) }),
          withTiming(1, { duration: 2200 }),
          withTiming(2, { duration: 400, easing: Easing.out(Easing.cubic) }),
          withTiming(2, { duration: 2200 }),
          withTiming(0, { duration: 400, easing: Easing.out(Easing.cubic) }),
        ),
        -1,
        false,
      );

      stage1SelectProgress.value = 0;
      stage1SelectProgress.value = withTiming(4, {
        duration: Math.max(1800, timings.toStage2Ms - 1200),
        easing: Easing.linear,
      });
    }

    return () => {
      cancelAnimation(marqueeA);
      cancelAnimation(marqueeB);
      cancelAnimation(dirPhase);
      cancelAnimation(stage1SelectProgress);
    };
  }, [
    activeStage,
    dirPhase,
    exitingStage,
    hasResolvedOutfits,
    marqueeA,
    marqueeB,
    reducedMotion,
    stage1SelectProgress,
    timings.toStage2Ms,
  ]);

  // Stage 2 Lookboard conveyor + optical scanner curtain.
  useEffect(() => {
    const x0 = centeredConveyorX(stageWidth, 0, STAGE2_CARD_W, STAGE2_STEP);
    const x1 = centeredConveyorX(stageWidth, 1, STAGE2_CARD_W, STAGE2_STEP);
    const x2 = centeredConveyorX(stageWidth, 2, STAGE2_CARD_W, STAGE2_STEP);
    const x3 = centeredConveyorX(stageWidth, 3, STAGE2_CARD_W, STAGE2_STEP);
    const x4 = centeredConveyorX(stageWidth, 4, STAGE2_CARD_W, STAGE2_STEP);

    if (reducedMotion || (activeStage !== 1 && exitingStage !== 1) || hasResolvedOutfits) {
      cancelAnimation(stage2X);
      cancelAnimation(scanY);
      stage2X.value = x1;
      scanY.value = 24;
      return;
    }

    if (activeStage === 1) {
      stage2X.value = x0;
      stage2X.value = withRepeat(
        withSequence(
          withTiming(x0, { duration: 1500 }),
          withTiming(x1, { duration: 850, easing: Easing.inOut(Easing.cubic) }),
          withTiming(x1, { duration: 5400 }),
          withTiming(x2, { duration: 750, easing: Easing.inOut(Easing.cubic) }),
          withTiming(x2, { duration: 1300 }),
          withTiming(x3, { duration: 750, easing: Easing.inOut(Easing.cubic) }),
          withTiming(x3, { duration: 1300 }),
          withTiming(x4, { duration: 750, easing: Easing.inOut(Easing.cubic) }),
          withTiming(x4, { duration: 1300 }),
          withTiming(x0, { duration: 900, easing: Easing.inOut(Easing.cubic) }),
        ),
        -1,
        false,
      );

      scanY.value = 0;
      scanY.value = withRepeat(
        withSequence(
          withTiming(STAGE2_APERTURE_H - SCANNER_HEIGHT, {
            duration: 1850,
            easing: Easing.inOut(Easing.sin),
          }),
          withTiming(0, {
            duration: 1850,
            easing: Easing.inOut(Easing.sin),
          }),
        ),
        -1,
        false,
      );
    }

    return () => {
      cancelAnimation(stage2X);
      cancelAnimation(scanY);
    };
  }, [activeStage, exitingStage, hasResolvedOutfits, reducedMotion, scanY, stage2X, stageWidth]);

  // Stage 3 Curated Editorial Showcase Runway + sequential 3-badge finalist tray lock.
  useEffect(() => {
    const e0 = centeredConveyorX(stageWidth, 0, STAGE3_CARD_W, STAGE3_STEP);
    const e1 = centeredConveyorX(stageWidth, 1, STAGE3_CARD_W, STAGE3_STEP);
    const e2 = centeredConveyorX(stageWidth, 2, STAGE3_CARD_W, STAGE3_STEP);

    if (reducedMotion || (activeStage !== 2 && exitingStage !== 2) || hasResolvedOutfits) {
      cancelAnimation(editorScrollX);
      cancelAnimation(stage3LockProgress);
      editorScrollX.value = e1;
      stage3LockProgress.value = 3;
      return;
    }

    if (activeStage === 2) {
      const stepMs = Math.max(1200, Math.round(timings.editorFocusCycleMs * 0.55));
      const glideMs = 680;

      editorScrollX.value = e0;
      editorScrollX.value = withRepeat(
        withSequence(
          withTiming(e0, { duration: stepMs }),
          withTiming(e1, { duration: glideMs, easing: Easing.inOut(Easing.cubic) }),
          withTiming(e1, { duration: stepMs }),
          withTiming(e2, { duration: glideMs, easing: Easing.inOut(Easing.cubic) }),
          withTiming(e2, { duration: stepMs }),
          withTiming(e1, { duration: glideMs, easing: Easing.inOut(Easing.cubic) }),
          withTiming(e1, { duration: stepMs }),
          withTiming(e0, { duration: glideMs, easing: Easing.inOut(Easing.cubic) }),
        ),
        -1,
        false,
      );

      stage3LockProgress.value = 0;
      stage3LockProgress.value = withTiming(3, {
        duration: Math.max(2400, timings.editorFocusCycleMs * 1.4),
        easing: Easing.linear,
      });
    }

    return () => {
      cancelAnimation(editorScrollX);
      cancelAnimation(stage3LockProgress);
    };
  }, [
    activeStage,
    editorScrollX,
    exitingStage,
    hasResolvedOutfits,
    reducedMotion,
    stage3LockProgress,
    stageWidth,
    timings.editorFocusCycleMs,
  ]);

  useEffect(() => {
    if (reducedMotion || hasResolvedOutfits) {
      cancelAnimation(corePulse);
      corePulse.value = 0;
      return;
    }
    corePulse.value = withRepeat(
      withSequence(
        withTiming(1, { duration: 1100, easing: Easing.inOut(Easing.sin) }),
        withTiming(0, { duration: 1100, easing: Easing.inOut(Easing.sin) }),
      ),
      -1,
      false,
    );
    return () => cancelAnimation(corePulse);
  }, [corePulse, hasResolvedOutfits, reducedMotion]);

  useEffect(() => {
    const target = isRevealStage ? 1 : activeStage === 0 ? 0.34 : activeStage === 1 ? 0.68 : 0.92;
    if (reducedMotion) {
      cancelAnimation(completeProgress);
      completeProgress.value = target;
      return;
    }
    completeProgress.value = withTiming(target, { duration: 520, easing: Easing.out(Easing.cubic) });
    return () => cancelAnimation(completeProgress);
  }, [activeStage, completeProgress, isRevealStage, reducedMotion]);

  const funnelDotStyle = useAnimatedStyle(() => ({
    transform: [{ scale: 0.85 + corePulse.value * 0.35 }],
    opacity: 0.65 + corePulse.value * 0.35,
  }));

  const selectionTraceStyle = useAnimatedStyle(() => {
    const p = stage1SelectProgress.value;
    const minD = Math.min(
      Math.abs(p - 0.7),
      Math.abs(p - 1.7),
      Math.abs(p - 2.7),
      Math.abs(p - 3.7),
    );
    const pulse = reducedMotion ? 0.45 : Math.max(0.25, 1 - minD * 3.2);
    return {
      opacity: pulse,
      transform: [{ scaleY: 0.85 + pulse * 0.25 }],
    };
  }, [reducedMotion]);

  const lensPulseStyle = useAnimatedStyle(() => {
    const p = stage1SelectProgress.value;
    const minD = Math.min(
      Math.abs(p - 0.7),
      Math.abs(p - 1.7),
      Math.abs(p - 2.7),
      Math.abs(p - 3.7),
    );
    const pulse = reducedMotion ? 0.3 : Math.max(0, 1 - minD * 3.5);
    return {
      opacity: 0.25 + pulse * 0.55,
      transform: [{ scale: 0.98 + pulse * 0.04 }],
    };
  }, [reducedMotion]);

  const stage2TrackStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: stage2X.value }],
  }));

  const scannerBeamStyle = useAnimatedStyle(() => ({
    transform: [{ translateY: scanY.value }],
  }));

  const stage3TrackStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: editorScrollX.value }],
  }));

  const progressFillStyle = useAnimatedStyle(() => {
    const p = completeProgress.value;
    return {
      transform: [
        { translateX: -(progressTrackW * (1 - p)) / 2 },
        { scaleX: p },
      ],
    };
  }, [progressTrackW]);

  const stageTabs = useMemo(
    () => [
      t('aiThinking.atelierTab1', { defaultValue: 'Director' }),
      visualCritic
        ? t('aiThinking.atelierTab2Visual', { defaultValue: 'Vision AI' })
        : t('aiThinking.atelierTab2Audit', { defaultValue: 'Rules' }),
      t('aiThinking.atelierTab3', { defaultValue: 'Editor' }),
    ],
    [t, visualCritic],
  );

  const slotLabels = useMemo<Record<GarmentSlotId, string>>(
    () => ({
      top: t('aiThinking.atelierSlotTop', { defaultValue: 'Top' }),
      outerwear: t('aiThinking.atelierSlotLayer', { defaultValue: 'Layer' }),
      bottom: t('aiThinking.atelierSlotBottom', { defaultValue: 'Bottom' }),
      shoes: t('aiThinking.atelierSlotShoes', { defaultValue: 'Shoes' }),
    }),
    [t],
  );

  const directionLabels = useMemo(
    () => [
      t('aiThinking.atelierDir1', { defaultValue: 'I · Signature' }),
      t('aiThinking.atelierDir2', { defaultValue: 'II · Refresh' }),
      t('aiThinking.atelierDir3', { defaultValue: 'III · Discovery' }),
    ],
    [t],
  );

  const decisionAxes = useMemo(
    () => [
      t('aiThinking.atelierAxisColor', { defaultValue: 'Color & palette' }),
      t('aiThinking.atelierAxisFit', { defaultValue: 'Silhouette & proportions' }),
      t('aiThinking.atelierAxisShoes', { defaultValue: 'Footwear balance' }),
      budgetLabel
        ? t('aiThinking.atelierAxisBudget', { defaultValue: 'Weather & budget' })
        : t('aiThinking.atelierAxisOccasion', { defaultValue: 'Weather & occasion' }),
    ],
    [budgetLabel, t],
  );

  const activeSwapSlot: GarmentSlotId = resolvedAnchor?.slot === 'shoes' ? 'outerwear' : 'shoes';
  const clashAxisIndex = activeSwapSlot === 'shoes' ? 2 : 1;
  const revealLooks = (resolvedOutfits ?? []).slice(0, 3);
  const curatedLabel = t('aiThinking.lookStatusCurated', { defaultValue: 'Selected' });

  const handleTheaterLayout = useCallback((event: LayoutChangeEvent) => {
    const w = event.nativeEvent.layout.width;
    if (w > 0) setStageWidth(w);
  }, []);

  const handleProgressLayout = useCallback((event: LayoutChangeEvent) => {
    const w = event.nativeEvent.layout.width;
    if (w > 0) setProgressTrackW(w);
  }, []);

  const showStage0 = !isRevealStage && (activeStage === 0 || exitingStage === 0);
  const showStage1 = !isRevealStage && (activeStage === 1 || exitingStage === 1);
  const showStage2 = !isRevealStage && (activeStage === 2 || exitingStage === 2);

  return (
    <View style={[styles.container, { paddingTop: Math.max(topInset, 8) + 52 }]}>
      <View
        pointerEvents="none"
        style={[
          styles.ambientAura,
          { backgroundColor: activeTheme.softFill },
        ]}
      />

      {/* Zone 1: Minimal Header (Stepper Capsule + Unified Inline Telemetry Row) */}
      <View style={styles.headerStack}>
        <View testID="aiThinkingPipeline" style={styles.pipelinePill}>
          {stageTabs.map((label, idx) => {
            const tabIdx = idx as AtelierStageIndex;
            const completed = isRevealStage || tabIdx < activeStage;
            const active = !isRevealStage && tabIdx === activeStage;
            const tabTheme = ATELIER_STAGE_THEMES[tabIdx];

            return (
              <React.Fragment key={tabIdx}>
                <View
                  testID={`aiThinkingStageTab-${tabIdx}`}
                  style={[
                    styles.stageTab,
                    active && {
                      backgroundColor: tabTheme.softFill,
                      borderColor: tabTheme.border,
                    },
                  ]}
                >
                  <View
                    style={[
                      styles.stageIndexCircle,
                      completed
                        ? styles.stageIndexCompleted
                        : active
                          ? { backgroundColor: tabTheme.accent }
                          : styles.stageIndexIdle,
                    ]}
                  >
                    {completed ? (
                      <Ionicons name="checkmark" size={11} color="#FFFFFF" />
                    ) : (
                      <ScaledText
                        style={[
                          styles.stageIndexText,
                          active && styles.stageIndexTextActive,
                        ]}
                      >
                        {idx + 1}
                      </ScaledText>
                    )}
                  </View>
                  <ScaledText
                    style={[
                      styles.stageTabLabel,
                      (active || completed) && styles.stageTabLabelActive,
                      active && { color: tabTheme.accent },
                    ]}
                    numberOfLines={1}
                  >
                    {label}
                  </ScaledText>
                </View>
                {idx < stageTabs.length - 1 && (
                  <ConnectorBar
                    completed={completed}
                    activeAccent={activeTheme.accent}
                    reducedMotion={reducedMotion}
                  />
                )}
              </React.Fragment>
            );
          })}
        </View>

        {!isRevealStage && (
          <View testID="aiThinkingFunnelPill" style={styles.telemetryRow}>
            <Animated.View
              style={[
                styles.funnelDot,
                { backgroundColor: activeTheme.accent },
                funnelDotStyle,
              ]}
            />
            <ScaledText style={styles.funnelText} numberOfLines={1}>
              {funnelText}
            </ScaledText>
            {contextRibbon.length > 0 && (
              <>
                <View style={styles.telemetryDivider} />
                <ScaledText style={styles.contextRibbon} numberOfLines={1}>
                  {contextRibbon}
                </ScaledText>
              </>
            )}
          </View>
        )}
      </View>

      {/* Zone 2: Simultaneous Directional Carriage Theater */}
      <View
        testID="aiThinkingTheater"
        style={styles.theater}
        onLayout={handleTheaterLayout}
      >
        {showStage0 && (
          <DirectionalStageLayer
            key="stage-0"
            mode={activeStage === 0 ? 'active' : 'exiting'}
            animateEnter={hasTransitionedRef.current}
            stageWidth={stageWidth}
            reducedMotion={reducedMotion}
            testID="aiThinkingStage1"
          >
            <View style={styles.conveyorWrap}>
              <View style={styles.runwayRowsStack}>
                <RunwayStrip
                  items={runwayRows.upperRow}
                  marqueeX={marqueeA}
                  stageWidth={stageWidth}
                  reducedMotion={reducedMotion}
                  rowKey="upper"
                />
                <RunwayStrip
                  items={runwayRows.lowerRow}
                  marqueeX={marqueeB}
                  stageWidth={stageWidth}
                  reducedMotion={reducedMotion}
                  rowKey="lower"
                />
              </View>

              <LinearGradient
                pointerEvents="none"
                colors={['rgba(248, 250, 255, 0.96)', 'rgba(248, 250, 255, 0)']}
                start={{ x: 0, y: 0.5 }}
                end={{ x: 1, y: 0.5 }}
                style={styles.edgeFadeLeft}
              />
              <LinearGradient
                pointerEvents="none"
                colors={['rgba(248, 250, 255, 0)', 'rgba(248, 250, 255, 0.96)']}
                start={{ x: 0, y: 0.5 }}
                end={{ x: 1, y: 0.5 }}
                style={styles.edgeFadeRight}
              />

              {/* Centered Sapphire Optical Decision Lens */}
              <View
                pointerEvents="none"
                testID={activeStage === 0 ? 'aiThinkingCompassRing' : undefined}
                style={[styles.opticalLens, { left: stageWidth / 2 - LENS_WIDTH / 2 }]}
              >
                <LinearGradient
                  colors={[
                    'rgba(29, 78, 216, 0.03)',
                    'rgba(29, 78, 216, 0.10)',
                    'rgba(29, 78, 216, 0.03)',
                  ]}
                  style={StyleSheet.absoluteFill}
                />
                <Animated.View style={[styles.lensPulseRing, lensPulseStyle]} />
                <View style={[styles.lensCorner, styles.lensCornerTL]} />
                <View style={[styles.lensCorner, styles.lensCornerTR]} />
                <View style={[styles.lensCorner, styles.lensCornerBL]} />
                <View style={[styles.lensCorner, styles.lensCornerBR]} />
              </View>
            </View>

            {/* Vertical Selection Trace Hairline linking Lens to Live Assembly Dock */}
            <Animated.View style={[styles.selectionTraceLine, selectionTraceStyle]} />

            {/* Live 4-Slot Outfit Assembly Dock */}
            <View
              testID={activeStage === 0 ? 'aiThinkingSelectionDock' : undefined}
              style={styles.selectionDockRow}
            >
              {SLOTS.map((slot, idx) => {
                const isAnchor = resolvedAnchor?.slot === slot;
                return (
                  <React.Fragment key={slot}>
                    <AssemblyDockSlot
                      slot={slot}
                      slotIndex={idx}
                      slotLabel={slotLabels[slot]}
                      photoUri={previewPhotos.slots[slot]}
                      swatchColor={paletteSwatches[idx] ?? '#1D4ED8'}
                      isAnchor={isAnchor}
                      exposeAnchorTestId={activeStage === 0 && isAnchor}
                      stage1SelectProgress={stage1SelectProgress}
                      reducedMotion={reducedMotion}
                    />
                    {idx < SLOTS.length - 1 && (
                      <HarmonyLinkLine
                        linkIndex={idx}
                        stage1SelectProgress={stage1SelectProgress}
                        reducedMotion={reducedMotion}
                      />
                    )}
                  </React.Fragment>
                );
              })}
            </View>

            <View style={styles.directionRow}>
              {directionLabels.map((label, idx) => (
                <DirectionPill
                  key={label}
                  label={label}
                  index={idx}
                  accent={activeTheme.accent}
                  dirPhase={dirPhase}
                  reducedMotion={reducedMotion}
                />
              ))}
            </View>
          </DirectionalStageLayer>
        )}

        {showStage1 && (
          <DirectionalStageLayer
            key="stage-1"
            mode={activeStage === 1 ? 'active' : 'exiting'}
            animateEnter
            stageWidth={stageWidth}
            reducedMotion={reducedMotion}
            testID="aiThinkingStage2"
          >
            <View style={styles.conveyorWrap}>
              <View style={styles.stage2Viewport}>
                <Animated.View style={[styles.stage2Track, stage2TrackStyle]}>
                  {stage2Lookboards.map((board, idx) => {
                    const statusLabel = visualCritic
                      ? board.isSwapLook
                        ? swapTriggered
                          ? t('aiThinking.lookStatusVision', { defaultValue: 'Photo OK' })
                          : t('aiThinking.lookStatusPolish', { defaultValue: 'Slot Swap' })
                        : t('aiThinking.lookStatusVision', { defaultValue: 'Photo OK' })
                      : t('aiThinking.lookStatusAudit', { defaultValue: 'Audited' });

                    return (
                      <Stage2LookboardCard
                        key={board.id}
                        board={board}
                        index={idx}
                        slotLabels={slotLabels}
                        anchorSlot={resolvedAnchor?.slot ?? null}
                        visualCritic={visualCritic}
                        swapTriggered={swapTriggered}
                        exposeActiveTestIds={activeStage === 1}
                        stage2X={stage2X}
                        stageWidth={stageWidth}
                        reducedMotion={reducedMotion}
                        lookChipTitle={t('aiThinking.lookChip', {
                          num: board.lookNumber,
                          defaultValue: `Look ${board.lookNumber}`,
                        })}
                        statusLabel={statusLabel}
                      />
                    );
                  })}
                </Animated.View>
              </View>

              <LinearGradient
                pointerEvents="none"
                colors={['rgba(248, 250, 255, 0.96)', 'rgba(248, 250, 255, 0)']}
                start={{ x: 0, y: 0.5 }}
                end={{ x: 1, y: 0.5 }}
                style={styles.edgeFadeLeft}
              />
              <LinearGradient
                pointerEvents="none"
                colors={['rgba(248, 250, 255, 0)', 'rgba(248, 250, 255, 0.96)']}
                start={{ x: 0, y: 0.5 }}
                end={{ x: 1, y: 0.5 }}
                style={styles.edgeFadeRight}
              />

              {/* Centered Vision AI Optical Inspection Aperture */}
              <View
                pointerEvents="none"
                testID={activeStage === 1 ? 'aiThinkingViewfinder' : undefined}
                style={[
                  styles.stage2Aperture,
                  { left: stageWidth / 2 - STAGE2_APERTURE_W / 2 },
                ]}
              >
                <View style={[styles.cornerBracket, styles.cornerTL]} />
                <View style={[styles.cornerBracket, styles.cornerTR]} />
                <View style={[styles.cornerBracket, styles.cornerBL]} />
                <View style={[styles.cornerBracket, styles.cornerBR]} />

                {!reducedMotion && (
                  <Animated.View
                    pointerEvents="none"
                    style={[styles.scannerBeamWrap, scannerBeamStyle]}
                  >
                    <LinearGradient
                      colors={[
                        'rgba(79, 70, 229, 0)',
                        'rgba(79, 70, 229, 0.16)',
                        'rgba(79, 70, 229, 0)',
                      ]}
                      style={StyleSheet.absoluteFill}
                    />
                    <View style={styles.scannerHairline} />
                  </Animated.View>
                )}
              </View>
            </View>

            {/* Reactive Criteria Chips */}
            <View
              testID={activeStage === 1 ? 'aiThinkingDecisionAxes' : undefined}
              style={styles.decisionMicroRow}
            >
              {decisionAxes.map((label, idx) => {
                const isClashPending = visualCritic && !swapTriggered && idx === clashAxisIndex;
                const settled = !isClashPending && (swapTriggered || idx < 2 || !visualCritic);
                return (
                  <DecisionChip
                    key={label}
                    label={label}
                    isClashPending={isClashPending}
                    settled={settled}
                    reducedMotion={reducedMotion}
                  />
                );
              })}
            </View>
          </DirectionalStageLayer>
        )}

        {showStage2 && (
          <DirectionalStageLayer
            key="stage-2"
            mode={activeStage === 2 ? 'active' : 'exiting'}
            animateEnter
            stageWidth={stageWidth}
            reducedMotion={reducedMotion}
            testID="aiThinkingStage3"
          >
            <View
              testID={activeStage === 2 ? 'aiThinkingEditorFan' : undefined}
              style={styles.conveyorWrap}
            >
              <View style={styles.stage3Viewport}>
                <Animated.View style={[styles.stage3Track, stage3TrackStyle]}>
                  {(['I', 'II', 'III'] as const).map((roman, idx) => {
                    const lookIndex = idx as 0 | 1 | 2;
                    return (
                      <Stage3ShowcaseCard
                        key={roman}
                        lookIndex={lookIndex}
                        romanNumeral={roman}
                        roleLabel={directionLabels[lookIndex]}
                        curatedLabel={curatedLabel}
                        lookSlots={previewPhotos.fanLooks[lookIndex]}
                        editorScrollX={editorScrollX}
                        stageWidth={stageWidth}
                        reducedMotion={reducedMotion}
                      />
                    );
                  })}
                </Animated.View>
              </View>

              <LinearGradient
                pointerEvents="none"
                colors={['rgba(248, 250, 255, 0.96)', 'rgba(248, 250, 255, 0)']}
                start={{ x: 0, y: 0.5 }}
                end={{ x: 1, y: 0.5 }}
                style={styles.edgeFadeLeft}
              />
              <LinearGradient
                pointerEvents="none"
                colors={['rgba(248, 250, 255, 0)', 'rgba(248, 250, 255, 0.96)']}
                start={{ x: 0, y: 0.5 }}
                end={{ x: 1, y: 0.5 }}
                style={styles.edgeFadeRight}
              />

              {/* Centered Emerald Editorial Aperture */}
              <View
                pointerEvents="none"
                style={[
                  styles.stage3Aperture,
                  { left: stageWidth / 2 - STAGE3_APERTURE_W / 2 },
                ]}
              >
                <View style={[styles.emeraldCorner, styles.cornerTL]} />
                <View style={[styles.emeraldCorner, styles.cornerTR]} />
                <View style={[styles.emeraldCorner, styles.cornerBL]} />
                <View style={[styles.emeraldCorner, styles.cornerBR]} />
              </View>
            </View>

            {/* Live Curated Finalist Tray */}
            <View
              testID={activeStage === 2 ? 'aiThinkingCuratedTray' : undefined}
              style={styles.curatedTrayRow}
            >
              {(['I', 'II', 'III'] as const).map((roman, idx) => (
                <React.Fragment key={roman}>
                  <CuratedTrayBadge
                    index={idx}
                    roman={roman}
                    stage3LockProgress={stage3LockProgress}
                    reducedMotion={reducedMotion}
                  />
                  {idx < 2 && (
                    <CuratedDiversityLine
                      linkIndex={idx}
                      stage3LockProgress={stage3LockProgress}
                      reducedMotion={reducedMotion}
                    />
                  )}
                </React.Fragment>
              ))}
            </View>
          </DirectionalStageLayer>
        )}

        {isRevealStage && (
          <DirectionalStageLayer
            key="stage-reveal"
            mode="active"
            animateEnter
            stageWidth={stageWidth}
            reducedMotion={reducedMotion}
            testID="aiThinkingReveal"
          >
            <View style={styles.revealRow}>
              {revealLooks.map((outfit, idx) => (
                <RevealOutfitCard
                  key={outfit.id || `reveal-${idx}`}
                  outfit={outfit}
                  index={idx}
                  totalCount={revealLooks.length}
                  reducedMotion={reducedMotion}
                />
              ))}
            </View>
          </DirectionalStageLayer>
        )}
      </View>

      {/* Zone 3: Ultra-Slim Frameless Editorial Progress Hairline */}
      <View
        testID="aiThinkingProgressTrack"
        style={styles.bottomProgressTrack}
        onLayout={handleProgressLayout}
      >
        <Animated.View
          style={[
            styles.bottomProgressFill,
            { backgroundColor: isRevealStage ? '#059669' : activeTheme.accent },
            progressFillStyle,
          ]}
        />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    paddingHorizontal: 18,
    paddingBottom: 20,
    justifyContent: 'space-between',
  },
  ambientAura: {
    position: 'absolute',
    top: -60,
    alignSelf: 'center',
    width: 340,
    height: 340,
    borderRadius: 170,
    opacity: 0.7,
  },
  headerStack: {
    alignItems: 'center',
    gap: 8,
  },
  pipelinePill: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'center',
    backgroundColor: 'rgba(255, 255, 255, 0.94)',
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.08)',
    borderRadius: 999,
    paddingHorizontal: 8,
    paddingVertical: 5,
    shadowColor: '#0F172A',
    shadowOpacity: 0.06,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 3 },
    elevation: 2,
  },
  stageTab: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: 'transparent',
    gap: 5,
  },
  stageIndexCircle: {
    width: 18,
    height: 18,
    borderRadius: 9,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stageIndexCompleted: {
    backgroundColor: '#059669',
  },
  stageIndexIdle: {
    backgroundColor: '#E2E8F0',
  },
  stageIndexText: {
    fontSize: 10,
    fontWeight: '700',
    color: '#64748B',
  },
  stageIndexTextActive: {
    color: '#FFFFFF',
  },
  stageTabLabel: {
    fontSize: 12,
    fontWeight: '600',
    color: '#526075',
  },
  stageTabLabelActive: {
    color: '#0A1931',
    fontWeight: '700',
  },
  connectorTrack: {
    width: 18,
    height: 2,
    backgroundColor: 'rgba(15, 23, 42, 0.08)',
    borderRadius: 1,
    marginHorizontal: 3,
    overflow: 'hidden',
  },
  connectorFill: {
    position: 'absolute',
    top: 0,
    right: 0,
    bottom: 0,
    left: 0,
    borderRadius: 1,
  },
  telemetryRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    maxWidth: '100%',
    paddingHorizontal: 10,
    paddingVertical: 3,
    gap: 6,
  },
  funnelDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  funnelText: {
    fontSize: 11.5,
    fontWeight: '600',
    color: '#0A1931',
    flexShrink: 1,
  },
  telemetryDivider: {
    width: 1,
    height: 10,
    backgroundColor: 'rgba(15, 23, 42, 0.14)',
  },
  contextRibbon: {
    fontSize: 11.5,
    fontWeight: '500',
    color: '#526075',
    flexShrink: 1,
  },
  theater: {
    flex: 1,
    width: '100%',
    alignItems: 'center',
    justifyContent: 'center',
    marginVertical: 4,
    overflow: 'hidden',
    position: 'relative',
  },
  stageCarriageLayer: {
    ...StyleSheet.absoluteFill,
    alignItems: 'center',
    justifyContent: 'center',
  },
  conveyorWrap: {
    width: '100%',
    paddingVertical: 10,
    position: 'relative',
    overflow: 'hidden',
    justifyContent: 'center',
  },
  runwayRowsStack: {
    gap: 10,
  },
  runwayViewport: {
    width: '100%',
    height: RUNWAY_CARD_H + 10,
    justifyContent: 'center',
    overflow: 'visible',
  },
  runwayTrack: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: RUNWAY_CARD_GAP,
  },
  runwayCard: {
    width: RUNWAY_CARD_W,
    height: RUNWAY_CARD_H,
    backgroundColor: '#FFFFFF',
    borderRadius: 14,
    borderWidth: 1.5,
    padding: 5,
    shadowColor: '#0F172A',
    shadowOpacity: 0.08,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 4 },
    elevation: 3,
  },
  runwayMat: {
    flex: 1,
    backgroundColor: '#F6F7FA',
    borderRadius: 9,
    overflow: 'hidden',
    padding: 4,
    alignItems: 'center',
    justifyContent: 'center',
  },
  runwayCardImage: {
    width: '100%',
    height: '100%',
  },
  edgeFadeLeft: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    left: 0,
    width: 44,
    zIndex: 8,
  },
  edgeFadeRight: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    right: 0,
    width: 44,
    zIndex: 8,
  },
  opticalLens: {
    position: 'absolute',
    top: 2,
    bottom: 2,
    width: LENS_WIDTH,
    borderRadius: 18,
    borderWidth: 1.5,
    borderColor: 'rgba(29, 78, 216, 0.35)',
    overflow: 'hidden',
    zIndex: 12,
  },
  lensPulseRing: {
    ...StyleSheet.absoluteFill,
    borderRadius: 17,
    borderWidth: 1.5,
    borderColor: '#1D4ED8',
  },
  lensCorner: {
    position: 'absolute',
    width: 12,
    height: 12,
    borderColor: '#1D4ED8',
  },
  lensCornerTL: {
    top: 4,
    left: 4,
    borderTopWidth: 2,
    borderLeftWidth: 2,
    borderTopLeftRadius: 5,
  },
  lensCornerTR: {
    top: 4,
    right: 4,
    borderTopWidth: 2,
    borderRightWidth: 2,
    borderTopRightRadius: 5,
  },
  lensCornerBL: {
    bottom: 4,
    left: 4,
    borderBottomWidth: 2,
    borderLeftWidth: 2,
    borderBottomLeftRadius: 5,
  },
  lensCornerBR: {
    bottom: 4,
    right: 4,
    borderBottomWidth: 2,
    borderRightWidth: 2,
    borderBottomRightRadius: 5,
  },
  selectionTraceLine: {
    width: 2,
    height: 14,
    borderRadius: 1,
    backgroundColor: '#1D4ED8',
    marginTop: 2,
  },
  selectionDockRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 2,
    marginBottom: 12,
  },
  dockSlotCard: {
    width: 64,
    height: 74,
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    borderWidth: 1.2,
    padding: 4,
    justifyContent: 'space-between',
    shadowColor: '#0F172A',
    shadowOpacity: 0.06,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 3 },
    elevation: 2,
  },
  dockSlotMat: {
    flex: 1,
    backgroundColor: '#F6F7FA',
    borderRadius: 8,
    overflow: 'hidden',
    padding: 3,
    alignItems: 'center',
    justifyContent: 'center',
  },
  dockSlotPhotoWrap: {
    width: '100%',
    height: '100%',
  },
  dockSlotImage: {
    width: '100%',
    height: '100%',
  },
  dockBadge: {
    position: 'absolute',
    top: 2,
    right: 2,
    width: 14,
    height: 14,
    borderRadius: 7,
    alignItems: 'center',
    justifyContent: 'center',
  },
  dockBadgeAnchor: {
    backgroundColor: '#C99B4E',
  },
  dockBadgePicked: {
    backgroundColor: '#1D4ED8',
  },
  dockLabelRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 4,
    marginTop: 3,
  },
  dockSwatchDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    borderWidth: 0.5,
    borderColor: 'rgba(15, 23, 42, 0.2)',
  },
  dockSlotLabel: {
    fontSize: 8.5,
    fontWeight: '600',
    color: '#526075',
  },
  harmonyLinkTrack: {
    width: 12,
    height: 2,
    backgroundColor: 'rgba(15, 23, 42, 0.10)',
    overflow: 'hidden',
  },
  harmonyLinkFill: {
    width: '100%',
    height: '100%',
    backgroundColor: '#1D4ED8',
  },
  directionRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    flexWrap: 'wrap',
    gap: 6,
  },
  directionPill: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(255, 255, 255, 0.88)',
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.08)',
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 5,
    gap: 5,
  },
  directionPillDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  directionPillText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#526075',
  },
  stage2Viewport: {
    width: '100%',
    height: STAGE2_CARD_H + 18,
    justifyContent: 'center',
    overflow: 'visible',
  },
  stage2Track: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: STAGE2_CARD_GAP,
  },
  stage2Card: {
    width: STAGE2_CARD_W,
    height: STAGE2_CARD_H,
    backgroundColor: '#FFFFFF',
    borderRadius: 18,
    borderWidth: 1.5,
    padding: 10,
    justifyContent: 'space-between',
    shadowColor: '#0F172A',
    shadowOpacity: 0.09,
    shadowRadius: 14,
    shadowOffset: { width: 0, height: 6 },
    elevation: 4,
  },
  stage2CardHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 6,
    gap: 6,
  },
  stage2CardTitle: {
    fontSize: 11,
    fontWeight: '700',
    color: '#0A1931',
    letterSpacing: 0.3,
  },
  stage2VerdictPill: {
    borderRadius: 999,
    paddingHorizontal: 7,
    paddingVertical: 2,
  },
  stage2VerdictOk: {
    backgroundColor: 'rgba(5, 150, 105, 0.11)',
  },
  stage2VerdictWarn: {
    backgroundColor: 'rgba(217, 119, 6, 0.14)',
  },
  stage2VerdictText: {
    fontSize: 9,
    fontWeight: '700',
  },
  stage2Grid: {
    flex: 1,
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    alignContent: 'space-between',
    gap: 6,
  },
  lookboardSlot: {
    width: 83,
    height: 84,
    backgroundColor: '#F6F7FA',
    borderRadius: 10,
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.07)',
    padding: 4,
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  lookboardSlotAnchor: {
    borderColor: '#C99B4E',
    borderWidth: 1.3,
  },
  lookboardSlotWarn: {
    borderColor: '#D97706',
    backgroundColor: 'rgba(254, 243, 199, 0.48)',
  },
  lookboardSlotSwapped: {
    borderColor: '#4F46E5',
  },
  lookboardPhotoWrap: {
    width: '100%',
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
    borderRadius: 6,
  },
  lookboardLayer: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  lookboardImage: {
    width: '100%',
    height: '100%',
  },
  lookboardSlotLabel: {
    fontSize: 8.5,
    fontWeight: '600',
    color: '#526075',
    marginTop: 2,
  },
  stage2Aperture: {
    position: 'absolute',
    top: (STAGE2_CARD_H + 18 + 20 - STAGE2_APERTURE_H) / 2,
    width: STAGE2_APERTURE_W,
    height: STAGE2_APERTURE_H,
    borderRadius: 22,
    borderWidth: 1.5,
    borderColor: 'rgba(79, 70, 229, 0.36)',
    overflow: 'hidden',
    zIndex: 12,
  },
  cornerBracket: {
    position: 'absolute',
    width: 14,
    height: 14,
    borderColor: '#4F46E5',
    zIndex: 4,
  },
  cornerTL: {
    top: 6,
    left: 6,
    borderTopWidth: 2,
    borderLeftWidth: 2,
    borderTopLeftRadius: 6,
  },
  cornerTR: {
    top: 6,
    right: 6,
    borderTopWidth: 2,
    borderRightWidth: 2,
    borderTopRightRadius: 6,
  },
  cornerBL: {
    bottom: 6,
    left: 6,
    borderBottomWidth: 2,
    borderLeftWidth: 2,
    borderBottomLeftRadius: 6,
  },
  cornerBR: {
    bottom: 6,
    right: 6,
    borderBottomWidth: 2,
    borderRightWidth: 2,
    borderBottomRightRadius: 6,
  },
  anchorLockBadge: {
    position: 'absolute',
    top: 2,
    right: 2,
    width: 15,
    height: 15,
    borderRadius: 7.5,
    backgroundColor: '#C99B4E',
    alignItems: 'center',
    justifyContent: 'center',
  },
  clashAlertBadge: {
    position: 'absolute',
    top: 2,
    right: 2,
    width: 16,
    height: 16,
    borderRadius: 8,
    backgroundColor: '#D97706',
    alignItems: 'center',
    justifyContent: 'center',
  },
  slotVerifiedBadge: {
    position: 'absolute',
    top: 2,
    right: 2,
    width: 14,
    height: 14,
    borderRadius: 7,
    backgroundColor: '#059669',
    alignItems: 'center',
    justifyContent: 'center',
  },
  swapBadge: {
    position: 'absolute',
    top: 2,
    right: 2,
    width: 17,
    height: 17,
    borderRadius: 8.5,
    backgroundColor: '#4F46E5',
    alignItems: 'center',
    justifyContent: 'center',
  },
  scannerBeamWrap: {
    position: 'absolute',
    left: 0,
    right: 0,
    height: SCANNER_HEIGHT,
    justifyContent: 'center',
  },
  scannerHairline: {
    height: 1.5,
    backgroundColor: 'rgba(79, 70, 229, 0.55)',
  },
  decisionMicroRow: {
    marginTop: 14,
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'center',
    gap: 8,
    maxWidth: 332,
  },
  decisionMicroPill: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(255, 255, 255, 0.86)',
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.08)',
    borderRadius: 999,
    paddingHorizontal: 9,
    paddingVertical: 4,
    gap: 5,
  },
  decisionMicroDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  decisionMicroCheck: {
    width: 13,
    height: 13,
    borderRadius: 6.5,
    backgroundColor: '#059669',
    alignItems: 'center',
    justifyContent: 'center',
  },
  decisionMicroLabel: {
    fontSize: 10.5,
    fontWeight: '600',
    color: '#526075',
  },
  stage3Viewport: {
    width: '100%',
    height: STAGE3_CARD_H + 18,
    justifyContent: 'center',
    overflow: 'visible',
  },
  stage3Track: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: STAGE3_CARD_GAP,
  },
  stage3Card: {
    width: STAGE3_CARD_W,
    height: STAGE3_CARD_H,
    backgroundColor: '#FFFFFF',
    borderRadius: 20,
    borderWidth: 1.5,
    padding: 10,
    justifyContent: 'space-between',
    overflow: 'hidden',
    shadowColor: '#0F172A',
    shadowOpacity: 0.1,
    shadowRadius: 14,
    shadowOffset: { width: 0, height: 6 },
    elevation: 4,
  },
  stage3CardHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 4,
    gap: 6,
  },
  stage3TitleGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    flex: 1,
  },
  stage3Roman: {
    fontSize: 12,
    fontWeight: '700',
    color: '#0A1931',
    letterSpacing: 0.6,
  },
  stage3RoleLabel: {
    fontSize: 10,
    fontWeight: '600',
    color: '#526075',
    flexShrink: 1,
  },
  stage3CuratedPill: {
    backgroundColor: 'rgba(5, 150, 105, 0.12)',
    borderRadius: 999,
    paddingHorizontal: 7,
    paddingVertical: 2,
  },
  stage3CuratedText: {
    fontSize: 9,
    fontWeight: '700',
    color: '#059669',
  },
  stage3Grid: {
    flex: 1,
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    alignContent: 'space-between',
    gap: 5,
  },
  stage3Cell: {
    width: 87,
    height: 82,
    backgroundColor: '#F6F7FA',
    borderRadius: 10,
    overflow: 'hidden',
    padding: 3,
  },
  stage3Image: {
    width: '100%',
    height: '100%',
  },
  stage3GaugeRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    marginTop: 6,
  },
  stage3GaugeTrack: {
    flex: 1,
    height: 3,
    borderRadius: 1.5,
    backgroundColor: 'rgba(15, 23, 42, 0.08)',
    overflow: 'hidden',
  },
  stage3GaugeFill: {
    width: '100%',
    height: '100%',
    borderRadius: 1.5,
  },
  stage3Aperture: {
    position: 'absolute',
    top: (STAGE3_CARD_H + 18 + 20 - STAGE3_APERTURE_H) / 2,
    width: STAGE3_APERTURE_W,
    height: STAGE3_APERTURE_H,
    borderRadius: 24,
    borderWidth: 1.5,
    borderColor: 'rgba(5, 150, 105, 0.36)',
    overflow: 'hidden',
    zIndex: 12,
  },
  emeraldCorner: {
    position: 'absolute',
    width: 14,
    height: 14,
    borderColor: '#C99B4E',
    zIndex: 4,
  },
  shimmerOverlay: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    width: SHIMMER_BEAM_WIDTH,
  },
  curatedTrayRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 12,
  },
  curatedTrayBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 11,
    paddingVertical: 5,
    borderRadius: 999,
    borderWidth: 1.2,
  },
  curatedTrayRoman: {
    fontSize: 11,
    fontWeight: '700',
    color: '#0A1931',
    letterSpacing: 0.6,
  },
  curatedTrayCheck: {
    width: 14,
    height: 14,
    borderRadius: 7,
    backgroundColor: '#059669',
    alignItems: 'center',
    justifyContent: 'center',
  },
  diversityLinkTrack: {
    width: 20,
    height: 2,
    backgroundColor: 'rgba(15, 23, 42, 0.10)',
    overflow: 'hidden',
  },
  diversityLinkFill: {
    width: '100%',
    height: '100%',
    backgroundColor: '#059669',
  },
  revealRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  revealCard: {
    width: 108,
    height: 158,
    backgroundColor: '#FFFFFF',
    borderRadius: 16,
    borderWidth: 1.5,
    borderColor: '#059669',
    padding: 7,
    shadowColor: '#0F172A',
    shadowOpacity: 0.1,
    shadowRadius: 14,
    shadowOffset: { width: 0, height: 6 },
    elevation: 5,
  },
  revealCollageGrid: {
    flex: 1,
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    alignContent: 'space-between',
    gap: 4,
  },
  revealCollageCell: {
    width: 44,
    height: 68,
    backgroundColor: '#F6F7FA',
    borderRadius: 7,
    overflow: 'hidden',
    padding: 2,
  },
  revealCollageImage: {
    width: '100%',
    height: '100%',
  },
  revealSeal: {
    position: 'absolute',
    top: -6,
    right: -6,
    width: 20,
    height: 20,
    borderRadius: 10,
    backgroundColor: '#059669',
    borderWidth: 2,
    borderColor: '#FFFFFF',
    alignItems: 'center',
    justifyContent: 'center',
  },
  bottomProgressTrack: {
    width: '100%',
    height: 2.5,
    borderRadius: 2,
    backgroundColor: 'rgba(15, 23, 42, 0.08)',
    overflow: 'hidden',
  },
  bottomProgressFill: {
    width: '100%',
    height: '100%',
    borderRadius: 2,
  },
});

export default AIThinkingAnimation;
