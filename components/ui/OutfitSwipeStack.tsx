/**
 * A physical, tactile alternative to a horizontal outfit carousel: the current
 * day's looks sit as a small stylist's deck. Drag the top card away to decide
 * ("SAVE" right, "SKIP" left) and the next look settles forward into place.
 * The same fly-off animation is exposed imperatively so the heart / dislike
 * icon buttons can trigger the identical motion as a real swipe.
 */
import React, { forwardRef, useImperativeHandle, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { View, StyleSheet, Dimensions, ActivityIndicator } from 'react-native';
import { useTranslation } from 'react-i18next';

import { Gesture, GestureDetector } from 'react-native-gesture-handler';
import Animated, {
  useSharedValue,
  useAnimatedStyle,
  withSpring,
  withTiming,
  runOnJS,
  interpolate,
  Extrapolation,
} from 'react-native-reanimated';
import { Ionicons } from '@expo/vector-icons';
import * as Haptics from 'expo-haptics';
import { ScaledText } from './ScaledText';
import { OutfitCollagePreview, type OutfitCollageItem } from './OutfitCollagePreview';
import { ExpoImage } from '../../src/components/MediaImage';


const { width: SCREEN_WIDTH } = Dimensions.get('window');
const SWIPE_THRESHOLD = SCREEN_WIDTH * 0.28;
const ROTATION_DEG = 10;
const CAPTION_BAR_HEIGHT = 52;
// Warm the next two cards while limiting concurrent full-resolution downloads.
const PREFETCH_LOOKAHEAD = 2;
// Bound the dedupe set so it can't grow unbounded across account switches
// (delete -> create reuses the same component instance in some navigations).
const MAX_PREFETCHED_URIS = 200;

const SPRING_BACK = { damping: 20, stiffness: 260, mass: 0.9 };
const SPRING_BACK_REDUCED = { damping: 1000, stiffness: 1000, mass: 1 };

export interface SwipeStackCard {
  key: string;
  items: OutfitCollageItem[];
  caption: string;
  wardrobeCount?: number;
  shopCount?: number;
}

export interface OutfitSwipeStackHandle {
  swipeRight: () => void;
  swipeLeft: () => void;
}

interface OutfitSwipeStackProps {
  cards: SwipeStackCard[];
  activeIndex: number;
  /**
   * Return `false` when the swipe is rejected (e.g. paywall gate) so the
   * card springs back instead of staying flown off-screen. A rejected swipe
   * without rollback desyncs the visual deck from `activeIndex` — the next
   * card shows through while Buy/share still read the old top card.
   */
  onSwipeRight: (card: SwipeStackCard) => boolean | void;
  onSwipeLeft: (card: SwipeStackCard) => boolean | void;
  /** Authorize before flying the card away; the current card stays visible while pending. */
  beforeSwipe?: (card: SwipeStackCard, direction: 'left' | 'right', signal: AbortSignal) => boolean | Promise<boolean>;
  reducedMotion?: boolean;
  height?: number;
  emptyState?: React.ReactNode;
}

const CardFace = React.memo(({ card, position, total, priority }: { card: SwipeStackCard; position: number; total: number; priority: 'low' | 'normal' | 'high' }) => (
  <View style={styles.cardInner}>
    <View style={styles.cardHeader}>
      <View style={styles.wardrobePill}>
        <View style={styles.wardrobeDot} />
        <ScaledText style={styles.wardrobePillText}>
          {card.wardrobeCount ? 'YOUR WARDROBE' : 'CURATED LOOK'}
        </ScaledText>
      </View>
      <View style={styles.lookCounter} accessibilityLabel={`Look ${position} of ${total}`}>
        <ScaledText style={styles.lookCounterCurrent}>{String(position).padStart(2, '0')}</ScaledText>
        <View style={styles.lookCounterRule} />
        <ScaledText style={styles.lookCounterTotal}>{String(total).padStart(2, '0')}</ScaledText>
      </View>
    </View>
    <OutfitCollagePreview
      items={card.items}
      backgroundColor="#F2F4F0"
      footerInset={CAPTION_BAR_HEIGHT}
      variant="lookboard"
      priority={priority}
    />
    <View style={styles.captionBar}>
      <View>
        <ScaledText style={styles.captionTitle}>{card.items.length}-piece outfit</ScaledText>
        <ScaledText style={styles.captionText} numberOfLines={1}>{card.caption}</ScaledText>
      </View>
      <View style={styles.pieceCountBadge}>
        <ScaledText style={styles.pieceCountText}>{card.items.length}</ScaledText>
        <Ionicons name="shirt-outline" size={13} color="#173A65" />
      </View>
    </View>
  </View>
));

export const OutfitSwipeStack = forwardRef<OutfitSwipeStackHandle, OutfitSwipeStackProps>(
  ({ cards, activeIndex, onSwipeRight, onSwipeLeft, beforeSwipe, reducedMotion = false, height = 420, emptyState }, ref) => {
    const { t } = useTranslation();
    const translateX = useSharedValue(0);
    const translateY = useSharedValue(0);
    const [busy, setBusy] = useState(false);
    const [checking, setChecking] = useState(false);
    const busyRef = useRef(false);
    const attemptRef = useRef(0);
    const mountedRef = useRef(true);
    const authorizationRef = useRef<AbortController | null>(null);

    const topCard = cards[activeIndex] ?? null;
    const midCard = cards[activeIndex + 1] ?? null;
    const backCard = cards[activeIndex + 2] ?? null;
    const identity = `${activeIndex}:${topCard?.key ?? ''}`;
    const identityRef = useRef(identity);
    identityRef.current = identity;
    useLayoutEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; attemptRef.current++; authorizationRef.current?.abort(); }; }, []);

    // The mid/back layers only start downloading their shop-catalog photos
    // once they scroll into view, so a swipe used to reveal a card whose
    // images hadn't loaded yet — pieces would pop in one at a time over the
    // next second. Prefetching a few cards ahead keeps the deck's images
    // already warm in the native image cache by the time a swipe reveals them.
    //
    // `prefetchedRef` remembers every URI already requested. Without it,
    // this effect re-issues `Image.prefetch` for the SAME uri every time it
    // re-runs — which happens on every re-render, not just real swipes,
    // because the caller rebuilds `cards` fresh each render. Re-prefetching a
    // URI that's already showing on screen (e.g. the current top card) can
    // make that already-loaded piece flicker — visible, then blank while the
    // redundant fetch redecodes, then visible again.
    const prefetchedRef = useRef<Set<string>>(new Set());
    // Content signature, not the array identity: the parent memoizes `cards`,
    // but any unrelated re-render with a fresh array must not re-fire network
    // work — and any real content swap must. One string compare decides.
    const cardsSignature = useMemo(
      () => cards
        .map((card) => `${card.key}:${card.items.map((item) => String(item.image ?? '')).join(',')}`)
        .join('|'),
      [cards],
    );
    const inactivePanGesture = useMemo(() => Gesture.Pan().enabled(false), []);
    useEffect(() => {
      // Evict the dedupe set if it grew huge (e.g. across account switches)
      // so it never holds hundreds of stale URIs from a previous user.
      if (prefetchedRef.current.size > MAX_PREFETCHED_URIS) {
        prefetchedRef.current.clear();
      }
      // Top, mid, and back cards (activeIndex..activeIndex+2) are already
      // mounted with prioritized <ExpoImage> tiles (high/normal/low). Skip
      // URIs currently mounted so prefetch never races on-screen decoders,
      // and warm the next unmounted cards ahead of promotion.
      const mountedUris = new Set<string>();
      cards.slice(activeIndex, activeIndex + 3).forEach((card) => {
        card.items.forEach((item) => {
          if (typeof item.image === 'string' && item.image) {
            mountedUris.add(item.image);
          }
        });
      });
      const upcoming: string[] = [];
      cards.slice(activeIndex + 3, activeIndex + 3 + PREFETCH_LOOKAHEAD).forEach((card) => {
        card.items.forEach((item) => {
          if (typeof item.image !== 'string' || !item.image) return;
          const uri = item.image;
          if (mountedUris.has(uri) || prefetchedRef.current.has(uri)) return;
          prefetchedRef.current.add(uri);
          upcoming.push(uri);
        });
      });
      if (upcoming.length === 0) return;
      // Yield briefly so the visible top card's priority="high" fetches claim
      // network/decode bandwidth first before warming off-screen cards.
      const timer = setTimeout(() => {
        ExpoImage.prefetch(upcoming, 'memory-disk').catch(() => {
          upcoming.forEach((uri) => prefetchedRef.current.delete(uri));
        });
      }, 150);
      return () => clearTimeout(timer);
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [cardsSignature, activeIndex]);

    const springConfig = reducedMotion ? SPRING_BACK_REDUCED : SPRING_BACK;
    const flyDuration = reducedMotion ? 0 : 90;

    const resetRejected = () => {
      busyRef.current = false;
      setBusy(false);
      setChecking(false);
      translateX.value = withSpring(0, springConfig);
      translateY.value = withSpring(0, springConfig);
    };
    const fireDecision = (direction: 'left' | 'right', attempt: number, expectedIdentity: string) => {
      if (!mountedRef.current || attempt !== attemptRef.current || expectedIdentity !== identityRef.current) return;
      const card = cards[activeIndex];
      if (!card) { resetRejected(); return; }
      Haptics.impactAsync(
        direction === 'right' ? Haptics.ImpactFeedbackStyle.Medium : Haptics.ImpactFeedbackStyle.Light,
      );
      let accepted;
      try { accepted = direction === 'right' ? onSwipeRight(card) : onSwipeLeft(card); }
      catch { resetRejected(); return; }
      if (accepted === false) {
        // Swipe was rejected (e.g. swipe quota exhausted → paywall opened).
        // The fly-off animation already completed, but `activeIndex` didn't
        // advance — spring the card back so the visual deck stays in sync
        // with the logical top card (Buy/share read from `activeIndex`).
        resetRejected();
      }
    };

    const triggerSwipe = async (direction: 'left' | 'right') => {
      const card = cards[activeIndex];
      if (busyRef.current || !card) return;
      busyRef.current = true;
      const attempt = ++attemptRef.current;
      const expectedIdentity = identity;
      setBusy(true);
      if (beforeSwipe) {
        const controller = new AbortController();
        authorizationRef.current = controller;
        setChecking(true);
        // Keep most of the current card visible while acknowledging the
        // direction immediately; rejected requests still spring fully back.
        translateX.value = withSpring((direction === 'right' ? 1 : -1) * SCREEN_WIDTH * 0.08, springConfig);
        translateY.value = withSpring(0, springConfig);
        let accepted = false;
        try { accepted = await beforeSwipe(card, direction, controller.signal); } catch { /* Rejection keeps the card visible. */ }
        if (!mountedRef.current || attempt !== attemptRef.current || expectedIdentity !== identityRef.current) return;
        authorizationRef.current = null;
        setChecking(false);
        if (!accepted) { resetRejected(); return; }
      }
      const toX = direction === 'right' ? SCREEN_WIDTH * 1.4 : -SCREEN_WIDTH * 1.4;
      // Deliberately NOT resetting translateX/Y to 0 here. That reset lands on
      // the UI thread within a frame or two, while `runOnJS(fireDecision)` has
      // to cross to the JS thread, run the parent's onSwipe* callback, update
      // `stackIndex`, and get a new render committed before `activeIndex`
      // (and therefore `topCard`) actually changes. Resetting position first
      // meant the card that was JUST swiped away — still `topCard` from
      // React's point of view for that whole gap — snapped back to full
      // visibility at center, i.e. the wrong outfit reappearing, until the
      // real next card finally landed. Position is reset in the
      // `useLayoutEffect` below instead, which only runs once `activeIndex`
      // has actually advanced, so by the time the card re-centers it's
      // already showing the correct outfit.
      translateX.value = withTiming(toX, { duration: flyDuration }, (finished) => {
        'worklet';
        if (finished) {
          runOnJS(fireDecision)(direction, attempt, expectedIdentity);
        }
      });
      translateY.value = withTiming(translateY.value * 0.4, { duration: flyDuration });
    };

    // Runs synchronously after `activeIndex` advances and the promoted card's
    // content has already committed, so the reset can never be visible on the
    // outgoing (wrong) card — see the comment in `triggerSwipe` above.
    useLayoutEffect(() => {
      authorizationRef.current?.abort();
      authorizationRef.current = null;
      attemptRef.current++;
      busyRef.current = false;
      setBusy(false);
      setChecking(false);
      translateX.value = 0;
      translateY.value = 0;
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [identity]);

    useImperativeHandle(ref, () => ({
      swipeRight: () => { void triggerSwipe('right'); },
      swipeLeft: () => { void triggerSwipe('left'); },
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }), [busy, activeIndex, cards, beforeSwipe, onSwipeRight, onSwipeLeft]);

    const panGesture = Gesture.Pan()
      .enabled(!busy && !!topCard)
      .activeOffsetX([-10, 10])
      .failOffsetY([-14, 14])
      .onUpdate((e) => {
        translateX.value = e.translationX;
        translateY.value = e.translationY * 0.25;
      })
      .onEnd((e) => {
        const passedThreshold = Math.abs(e.translationX) > SWIPE_THRESHOLD || Math.abs(e.velocityX) > 900;
        if (passedThreshold) {
          runOnJS(triggerSwipe)(e.translationX > 0 ? 'right' : 'left');
        } else {
          translateX.value = withSpring(0, springConfig);
          translateY.value = withSpring(0, springConfig);
        }
      });

    const topCardStyle = useAnimatedStyle(() => {
      const rotate = interpolate(
        translateX.value,
        [-SCREEN_WIDTH, 0, SCREEN_WIDTH],
        [-ROTATION_DEG, 0, ROTATION_DEG],
        Extrapolation.CLAMP,
      );
      return {
        transform: [
          { translateX: translateX.value },
          { translateY: translateY.value },
          { rotate: `${rotate}deg` },
        ],
      };
    });

    const midCardStyle = useAnimatedStyle(() => {
      const progress = interpolate(
        Math.abs(translateX.value),
        [0, SWIPE_THRESHOLD],
        [0, 1],
        Extrapolation.CLAMP,
      );
      return {
        transform: [
          { translateY: interpolate(progress, [0, 1], [14, 0]) },
          { scale: interpolate(progress, [0, 1], [0.94, 1]) },
        ],
      };
    });

    const saveStampStyle = useAnimatedStyle(() => ({
      opacity: interpolate(translateX.value, [20, SWIPE_THRESHOLD], [0, 1], Extrapolation.CLAMP),
    }));
    const skipStampStyle = useAnimatedStyle(() => ({
      opacity: interpolate(translateX.value, [-SWIPE_THRESHOLD, -20], [1, 0], Extrapolation.CLAMP),
    }));

    return (
      <View style={[styles.stage, { height }]}>
        {[
          { card: backCard, role: 'back' as const, position: activeIndex + 3 },
          { card: midCard, role: 'mid' as const, position: activeIndex + 2 },
          { card: topCard, role: 'top' as const, position: activeIndex + 1 },
        ].filter((entry): entry is { card: SwipeStackCard; role: 'back' | 'mid' | 'top'; position: number } => !!entry.card)
          .map(({ card, role, position }) => (
            // The same keyed hierarchy is retained as a card moves from back
            // to middle to top, avoiding repeated native image view mounts.
            <GestureDetector key={card.key} gesture={role === 'top' ? panGesture : inactivePanGesture}>
              <Animated.View
                testID={role === 'top' ? `swipe-card-${card.key}` : undefined}
                style={[styles.cardSlot, role === 'back' ? styles.backSlot : role === 'mid' ? midCardStyle : topCardStyle]}
              >
                <CardFace
                  card={card}
                  position={position}
                  total={cards.length}
                  priority={role === 'top' ? 'high' : role === 'mid' ? 'normal' : 'low'}
                />
                {role === 'top' && checking && <View pointerEvents="none" style={styles.authorizationIndicator}><ActivityIndicator testID="swipe-authorization-pending" accessibilityLabel={t('common.loading')} color="#0A1931" /></View>}
                {role === 'top' && <>
                  <Animated.View pointerEvents="none" style={[styles.stamp, styles.stampSave, saveStampStyle]}>
                    <Ionicons name="heart" size={15} color="#FFFFFF" />
                    <ScaledText style={styles.stampSaveText}>SAVE</ScaledText>
                  </Animated.View>
                  <Animated.View pointerEvents="none" style={[styles.stamp, styles.stampSkip, skipStampStyle]}>
                    <Ionicons name="close" size={16} color="#0A1931" />
                    <ScaledText style={styles.stampSkipText}>SKIP</ScaledText>
                  </Animated.View>
                </>}
              </Animated.View>
            </GestureDetector>
          ))}
        {!topCard && (emptyState ?? null)}
      </View>
    );
  },
);

const styles = StyleSheet.create({
  authorizationIndicator: { position: 'absolute', top: 12, right: 12, padding: 8, borderRadius: 20, backgroundColor: '#FFFFFF' },
  stage: {
    width: '100%',
  },
  cardSlot: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
  },
  backSlot: {
    transform: [{ translateY: 26 }, { scale: 0.88 }],
    opacity: 0.7,
  },
  cardInner: {
    flex: 1,
    borderRadius: 28,
    backgroundColor: 'rgba(255,255,255,0.96)',
    borderWidth: 1,
    borderColor: 'rgba(24,58,103,0.08)',
    overflow: 'hidden',
    shadowColor: '#173A65',
    shadowOffset: { width: 0, height: 10 },
    shadowOpacity: 0.08,
    shadowRadius: 22,
    elevation: 5,
  },
  cardHeader: {
    position: 'absolute',
    zIndex: 10,
    top: 0,
    left: 0,
    right: 0,
    height: 48,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 14,
  },
  wardrobePill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 9,
    paddingVertical: 6,
    borderRadius: 999,
    backgroundColor: 'rgba(255,255,255,0.82)',
  },
  wardrobeDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: '#58734E',
  },
  wardrobePillText: {
    color: '#334238',
    fontSize: 8,
    fontWeight: '800',
    letterSpacing: 0.65,
  },
  lookCounter: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  lookCounterCurrent: {
    color: '#173A65',
    fontSize: 12,
    fontWeight: '800',
  },
  lookCounterRule: {
    width: 16,
    height: 1,
    backgroundColor: 'rgba(23,58,101,0.3)',
  },
  lookCounterTotal: {
    color: 'rgba(23,58,101,0.45)',
    fontSize: 10,
    fontWeight: '700',
  },
  captionBar: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    height: CAPTION_BAR_HEIGHT,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    backgroundColor: 'rgba(255,255,255,0.96)',
    borderTopWidth: 1,
    borderTopColor: 'rgba(24,58,103,0.06)',
  },
  captionText: {
    fontSize: 9,
    color: '#718096',
    flexShrink: 1,
  },
  captionTitle: {
    fontSize: 11,
    lineHeight: 15,
    color: '#17263B',
    fontWeight: '700',
  },
  pieceCountBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingHorizontal: 9,
    paddingVertical: 6,
    borderRadius: 999,
    backgroundColor: '#EEF2F7',
  },
  pieceCountText: {
    fontSize: 10,
    color: '#173A65',
    fontWeight: '800',
  },
  stamp: {
    position: 'absolute',
    top: 22,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 999,
    borderWidth: 2.5,
  },
  stampSave: {
    right: 20,
    backgroundColor: '#0A1931',
    borderColor: '#0A1931',
    transform: [{ rotate: '8deg' }],
  },
  stampSaveText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '800',
    letterSpacing: 1,
  },
  stampSkip: {
    left: 20,
    backgroundColor: '#FFFFFF',
    borderColor: '#0A1931',
    transform: [{ rotate: '-8deg' }],
  },
  stampSkipText: {
    color: '#0A1931',
    fontSize: 13,
    fontWeight: '800',
    letterSpacing: 1,
  },
});

export default OutfitSwipeStack;
