import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Animated,
  Easing,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import { ExpoImage as MediaImage } from './MediaImage';
import useAuthStore from '../../store/auth';
import { isTryOnResult, optionalViewUrls, resolveMannequin, viewUrls } from '../services/mannequinService';
import { bucketForFit, readFit, validSpec } from '../services/mannequinFit';
import type { BodySpec3D, MannequinViews, TryOnAngle } from '../types/mannequin';

const UNIFIED_ANGLES = [
  { viewKey: 'frontUrl', apiAngle: 'front', labelKey: 'mannequinTryOn.angles.frontUrl' },
  { viewKey: 'left34Url', apiAngle: 'left34', labelKey: 'mannequinTryOn.angles.threeQuarter' },
  { viewKey: 'sideUrl', apiAngle: 'side', labelKey: 'mannequinTryOn.angles.sideUrl' },
  { viewKey: 'backUrl', apiAngle: 'back', labelKey: 'mannequinTryOn.angles.backUrl' },
] as const;

type Angle = (typeof UNIFIED_ANGLES)[number]['viewKey'];

const API_TO_VIEW: Record<TryOnAngle, Angle> = {
  front: 'frontUrl',
  left34: 'left34Url',
  side: 'sideUrl',
  back: 'backUrl',
};

interface Props {
  mannequinSpec: BodySpec3D;
  compositeUri?: string | null;
  resultsByAngle?: Partial<Record<TryOnAngle, string>>;
  activeAngle?: TryOnAngle;
  loadingAngle?: TryOnAngle | null;
  onSelectAngle?: (angle: TryOnAngle) => void;
  testID?: string;
  width?: number;
  height?: number;
  prefetchFit?: boolean;
  isBusy?: boolean;
  elapsedSeconds?: number;
  isSaving?: boolean;
  isSaved?: boolean;
  isSharing?: boolean;
  onSaveLook?: () => void;
  onShareLook?: () => void;
}

export default function MannequinCanvas({
  mannequinSpec: spec,
  compositeUri,
  resultsByAngle,
  activeAngle,
  loadingAngle = null,
  onSelectAngle,
  width = 369,
  height = 540,
  testID = 'mannequinCanvas',
  prefetchFit,
  isBusy = false,
  elapsedSeconds = 0,
  isSaving = false,
  isSaved = false,
  isSharing = false,
  onSaveLook,
  onShareLook,
}: Props) {
  const { t } = useTranslation();
  const session = useAuthStore((state) => state.session);
  const token = session?.access_token;
  const owner = session?.user.id;
  const id = validSpec(spec) ? spec.mannequinBucketId : '';
  const [internalAngle, setInternalAngle] = useState<TryOnAngle>('front');
  const [resolved, setResolved] = useState<{ owner: string; id: string; views: MannequinViews }>();
  const [retry, setRetry] = useState(0);
  const [failed, setFailed] = useState('');
  const [loaded, setLoaded] = useState('');
  const [dressed, setDressed] = useState(false);
  const [ready, setReady] = useState('');
  const [zoomOpen, setZoomOpen] = useState(false);
  const { width: windowWidth, height: windowHeight } = useWindowDimensions();
  const fade = useRef(new Animated.Value(0)).current;
  const scanY = useRef(new Animated.Value(0)).current;
  const headers = useMemo(() => ({ Authorization: 'Bearer ' + token }), [token]);

  const trusted = !!owner && resolved?.owner === owner;
  useEffect(() => {
    if (!owner || !id || trusted) return;
    let active = true;
    resolveMannequin(id)
      .then((views) => {
        if (active) setResolved({ owner, id, views });
      })
      .catch(() => {
        if (active) setFailed(id);
      });
    return () => {
      active = false;
    };
  }, [owner, id, trusted, retry]);

  const views = useMemo(() => {
    if (!trusted || !id) return undefined;
    const base = resolved?.id === id ? resolved.views : viewUrls(id);
    const extras = optionalViewUrls(id);
    return {
      ...base,
      sideUrl: base.sideUrl || extras.sideUrl,
      backUrl: base.backUrl || extras.backUrl,
    };
  }, [trusted, id, resolved]);

  const currentApiAngle: TryOnAngle = activeAngle ?? internalAngle;
  const effectiveAngle: Angle = API_TO_VIEW[currentApiAngle] ?? 'frontUrl';
  const bare = views?.[effectiveAngle];

  const validResults = useMemo(() => {
    const map: Partial<Record<TryOnAngle, string>> = {};
    if (!token || !trusted || !id) return map;
    if (resultsByAngle) {
      for (const { apiAngle } of UNIFIED_ANGLES) {
        const uri = resultsByAngle[apiAngle];
        if (uri && isTryOnResult(uri, id)) {
          map[apiAngle] = uri;
        }
      }
    }
    if (!map.front && compositeUri && isTryOnResult(compositeUri, id)) {
      map.front = compositeUri;
    }
    return map;
  }, [resultsByAngle, compositeUri, token, trusted, id]);

  const hasAnyResult = Object.keys(validResults).length > 0;
  const result = validResults[currentApiAngle] ?? '';
  const hasFailedResult = !!result && failed === result;

  const prevHasResult = useRef(false);
  const prevBucketId = useRef(id);

  useEffect(() => {
    const bucketChanged = prevBucketId.current !== id;
    prevBucketId.current = id;

    if (!hasAnyResult || bucketChanged) {
      prevHasResult.current = hasAnyResult;
      setDressed(hasAnyResult);
      if (!hasAnyResult) {
        setReady('');
        setZoomOpen(false);
        fade.setValue(0);
      }
      return;
    }

    if (!prevHasResult.current && hasAnyResult) {
      prevHasResult.current = true;
      if (!activeAngle) setInternalAngle('front');
      setDressed(true);
      setReady('');
      setZoomOpen(false);
      fade.setValue(0);
    }
  }, [hasAnyResult, id, activeAngle, fade]);

  useEffect(() => {
    const transition = Animated.timing(fade, {
      toValue: dressed && !!result && ready === result ? 1 : 0,
      duration: 240,
      useNativeDriver: true,
    });
    transition.start();
    return () => transition.stop();
  }, [fade, dressed, ready, result]);

  useEffect(() => {
    if (!isBusy) {
      scanY.setValue(0);
      return;
    }
    const travel = Math.max(120, height - 40);
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(scanY, {
          toValue: travel,
          duration: 1800,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
        Animated.timing(scanY, {
          toValue: 0,
          duration: 1800,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
      ])
    );
    loop.start();
    return () => loop.stop();
  }, [isBusy, scanY, height]);

  useEffect(() => {
    if (!prefetchFit || !id || !trusted || !token || !bare || loaded !== bare) return;
    const timer = setTimeout(() => {
      const fit = readFit(id);
      const urls: string[] = [];
      for (const key of ['height', 'shoulders', 'taper', 'build'] as const) {
        for (const next of [fit[key] - 1, fit[key] + 1]) {
          if (next < 0 || next > (key === 'build' ? 3 : 2)) continue;
          const nextId = bucketForFit({ ...fit, [key]: next });
          const nextUrl =
            effectiveAngle === 'sideUrl' || effectiveAngle === 'backUrl'
              ? optionalViewUrls(nextId)[effectiveAngle]
              : viewUrls(nextId)[effectiveAngle];
          if (nextUrl) urls.push(nextUrl);
        }
      }
      if (urls.length) {
        void MediaImage.prefetch(urls, { headers, cachePolicy: 'memory' }).catch(() => undefined);
      }
    }, 280);
    return () => clearTimeout(timer);
  }, [id, bare, loaded, trusted, prefetchFit, token, headers, effectiveAngle]);

  const studioError = !id || !token || failed === id || (!!bare && failed === bare);
  const showDressedActions =
    hasAnyResult && !hasFailedResult && (!!ready && (!result || ready === result));

  const handleSelectAngle = (nextAngle: TryOnAngle) => {
    if (onSelectAngle) {
      onSelectAngle(nextAngle);
    } else {
      setInternalAngle(nextAngle);
    }
  };

  const renderAnglePill = (testIdPrefix: string) => (
    <View style={styles.glassPill}>
      {UNIFIED_ANGLES.map(({ viewKey, apiAngle, labelKey }) => {
        const selected = currentApiAngle === apiAngle;
        const isAngleLoading = hasAnyResult && loadingAngle === apiAngle;
        return (
          <Pressable
            key={viewKey}
            testID={`${testIdPrefix}${viewKey}`}
            accessibilityRole="button"
            accessibilityState={{ selected }}
            disabled={isAngleLoading}
            onPress={() => handleSelectAngle(apiAngle)}
            style={[styles.pillOption, selected && styles.pillOptionActive]}
          >
            {isAngleLoading ? (
              <ActivityIndicator size="small" color={selected ? '#FFFFFF' : '#122F45'} />
            ) : (
              <Text style={[styles.pillText, selected && styles.pillTextActive]}>
                {t(labelKey)}
              </Text>
            )}
          </Pressable>
        );
      })}
    </View>
  );

  const zoomImageUri = dressed && result && !hasFailedResult ? result : bare;

  return (
    <View testID={testID} style={styles.wrap}>
      <View style={[styles.studioCard, { width, height }]}>
        <View style={styles.stageFrame}>
          {bare && token && !studioError && (
            <MediaImage
              key={bare + retry}
              testID="mannequinBare"
              source={{ uri: bare, headers }}
              style={styles.stageImage}
              contentFit="contain"
              cachePolicy="memory"
              transition={prefetchFit ? 0 : 100}
              onLoad={() => setLoaded(bare)}
              onError={() => setFailed(bare)}
            />
          )}
          {result && !hasFailedResult && (
            <Pressable
              testID="mannequinZoomTrigger"
              disabled={!showDressedActions || !dressed || isBusy}
              onPress={() => setZoomOpen(true)}
              style={styles.stageImage}
            >
              <Animated.View pointerEvents="none" style={[StyleSheet.absoluteFill, { opacity: fade }]}>
                <MediaImage
                  key={result}
                  testID="mannequinDressed"
                  source={{ uri: result, headers }}
                  style={StyleSheet.absoluteFill}
                  cachePolicy="memory"
                  contentFit="contain"
                  onLoad={() => setReady(result)}
                  onError={() => {
                    setDressed(false);
                    setFailed(result);
                  }}
                />
              </Animated.View>
            </Pressable>
          )}
          {studioError ? (
            <Pressable
              testID="retryMannequin"
              style={styles.centerFallback}
              onPress={() => {
                setFailed('');
                setResolved(undefined);
                setRetry((n) => n + 1);
              }}
            >
              <Ionicons name="refresh-outline" size={22} color="#122F45" />
              <Text style={styles.hint}>
                {token ? t('mannequinTryOn.modelUnavailable') : t('mannequinTryOn.signInToView')}
              </Text>
            </Pressable>
          ) : (
            (!bare || loaded !== bare || (dressed && !!result && ready !== result)) && (
              <View style={styles.loading}>
                <ActivityIndicator color="#122F45" />
              </View>
            )
          )}
        </View>

        {isBusy && (
          <View pointerEvents="none" style={styles.busyVeil} testID="drapeProgressOverlay">
            <Animated.View
              testID="drapeScanline"
              style={[styles.scanline, { transform: [{ translateY: scanY }] }]}
            />
            {elapsedSeconds > 0 && (
              <View style={styles.elapsedPill}>
                <Text style={styles.elapsedText}>{`${elapsedSeconds}s`}</Text>
              </View>
            )}
          </View>
        )}

        {showDressedActions && !isBusy && (
          <>
            <View style={styles.floatingTopLeftRow}>
              <Pressable
                testID="expandZoomBtn"
                accessibilityRole="button"
                accessibilityLabel={t('mannequinTryOn.zoomInspect')}
                onPress={() => setZoomOpen(true)}
                style={styles.smallCircleAction}
              >
                <Ionicons name="expand-outline" size={17} color="#122F45" />
              </Pressable>
              <Pressable
                testID="compareToggleBtn"
                accessibilityRole="button"
                accessibilityLabel={t('mannequinTryOn.compareToggle')}
                accessibilityState={{ selected: !dressed }}
                onPress={() => setDressed((prev) => !prev)}
                style={[styles.smallCircleAction, !dressed && styles.smallCircleActionActive]}
              >
                <Ionicons
                  name={dressed ? 'eye-outline' : 'eye-off-outline'}
                  size={17}
                  color={!dressed ? '#FFFFFF' : '#122F45'}
                />
              </Pressable>
            </View>

            <View style={styles.floatingTopRight}>
              {onSaveLook && (
                <Pressable
                  testID="saveLookBtn"
                  accessibilityRole="button"
                  accessibilityLabel={t('mannequinTryOn.saveLook')}
                  disabled={isSaving}
                  onPress={onSaveLook}
                  style={[styles.circleAction, isSaved && styles.circleActionSaved]}
                >
                  {isSaving ? (
                    <ActivityIndicator size="small" color="#122F45" />
                  ) : (
                    <Ionicons
                      name={isSaved ? 'checkmark' : 'bookmark-outline'}
                      size={18}
                      color={isSaved ? '#156A43' : '#122F45'}
                    />
                  )}
                </Pressable>
              )}
              {onShareLook && (
                <Pressable
                  testID="shareLookBtn"
                  accessibilityRole="button"
                  accessibilityLabel={t('mannequinTryOn.shareLook')}
                  disabled={isSharing}
                  onPress={onShareLook}
                  style={styles.circleAction}
                >
                  {isSharing ? (
                    <ActivityIndicator size="small" color="#122F45" />
                  ) : (
                    <Ionicons name="share-outline" size={18} color="#122F45" />
                  )}
                </Pressable>
              )}
            </View>
          </>
        )}

        {!isBusy && !studioError && (
          <View style={styles.bottomFloorCenter}>{renderAnglePill('angle-')}</View>
        )}
      </View>

      {hasFailedResult && (
        <Text style={styles.hint}>{t('mannequinTryOn.resultUnavailable')}</Text>
      )}

      {hasAnyResult && !hasFailedResult && (
        <Modal
          visible={zoomOpen}
          transparent={false}
          animationType="fade"
          onRequestClose={() => setZoomOpen(false)}
        >
          <View testID="mannequinZoomModal" style={styles.zoomBackdrop}>
            <ScrollView
              testID="zoomScrollView"
              maximumZoomScale={3}
              minimumZoomScale={1}
              centerContent
              showsHorizontalScrollIndicator={false}
              showsVerticalScrollIndicator={false}
              contentContainerStyle={styles.zoomContent}
            >
              {zoomImageUri ? (
                <MediaImage
                  testID="zoomedMannequinImage"
                  source={{ uri: zoomImageUri, headers }}
                  style={{ width: windowWidth, height: Math.round(windowHeight * 0.86) }}
                  contentFit="contain"
                  cachePolicy="memory"
                />
              ) : null}
            </ScrollView>
            <Pressable
              testID="zoomCompareBtn"
              accessibilityRole="button"
              accessibilityLabel={t('mannequinTryOn.compareToggle')}
              accessibilityState={{ selected: !dressed }}
              onPress={() => setDressed((prev) => !prev)}
              style={[styles.zoomCompareBtn, !dressed && styles.zoomCompareBtnActive]}
            >
              <Ionicons
                name={dressed ? 'eye-outline' : 'eye-off-outline'}
                size={20}
                color={!dressed ? '#FFFFFF' : '#102A40'}
              />
            </Pressable>
            <Pressable
              testID="closeZoomModalBtn"
              accessibilityRole="button"
              accessibilityLabel={t('mannequinTryOn.closeZoom')}
              onPress={() => setZoomOpen(false)}
              style={styles.zoomCloseBtn}
            >
              <Ionicons name="close" size={22} color="#102A40" />
            </Pressable>
            <View style={styles.zoomBottomCenter}>{renderAnglePill('zoomAngle-')}</View>
          </View>
        </Modal>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { alignItems: 'center' },
  studioCard: {
    backgroundColor: '#F3F4F6',
    borderRadius: 28,
    overflow: 'hidden',
    position: 'relative',
  },
  stageFrame: {
    flex: 1,
    paddingTop: 0,
    paddingBottom: 0,
    justifyContent: 'center',
    alignItems: 'center',
  },
  stageImage: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    left: 0,
    right: 0,
  },
  centerFallback: {
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingHorizontal: 20,
  },
  loading: {
    backgroundColor: 'rgba(255,255,255,0.85)',
    borderRadius: 999,
    padding: 10,
  },
  hint: { fontSize: 12, color: '#475F70', textAlign: 'center' },
  busyVeil: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: 'rgba(243, 244, 246, 0.28)',
  },
  scanline: {
    position: 'absolute',
    top: 12,
    left: 16,
    right: 16,
    height: 2,
    borderRadius: 1,
    backgroundColor: '#122F45',
    shadowColor: '#122F45',
    shadowOpacity: 0.45,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
  },
  elapsedPill: {
    position: 'absolute',
    top: 12,
    left: 12,
    backgroundColor: 'rgba(18, 47, 69, 0.85)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 999,
  },
  elapsedText: {
    color: '#FFFFFF',
    fontSize: 11,
    fontWeight: '700',
  },
  floatingTopLeftRow: {
    position: 'absolute',
    top: 12,
    left: 12,
    flexDirection: 'row',
    gap: 8,
  },
  smallCircleAction: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: 'rgba(255, 255, 255, 0.86)',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  smallCircleActionActive: {
    backgroundColor: '#122F45',
    borderColor: '#122F45',
  },
  floatingTopRight: {
    position: 'absolute',
    top: 12,
    right: 12,
    flexDirection: 'row',
    gap: 8,
  },
  circleAction: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: 'rgba(255, 255, 255, 0.86)',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  circleActionSaved: {
    backgroundColor: 'rgba(234, 247, 240, 0.94)',
    borderColor: 'rgba(21, 106, 67, 0.25)',
  },
  bottomFloorCenter: {
    position: 'absolute',
    bottom: 10,
    left: 12,
    right: 12,
    alignItems: 'center',
  },
  glassPill: {
    height: 32,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(255, 255, 255, 0.84)',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.08)',
    borderRadius: 999,
    padding: 2,
    gap: 2,
  },
  pillOption: {
    height: 26,
    minWidth: 44,
    paddingHorizontal: 10,
    borderRadius: 999,
    justifyContent: 'center',
    alignItems: 'center',
  },
  pillOptionActive: {
    backgroundColor: '#122F45',
  },
  pillText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#334C5E',
  },
  pillTextActive: {
    color: '#FFFFFF',
  },
  zoomBackdrop: {
    flex: 1,
    backgroundColor: '#F3F4F6',
    position: 'relative',
  },
  zoomContent: {
    flexGrow: 1,
    justifyContent: 'center',
    alignItems: 'center',
  },
  zoomCompareBtn: {
    position: 'absolute',
    top: 52,
    left: 16,
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: 'rgba(255, 255, 255, 0.92)',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.1)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  zoomCompareBtnActive: {
    backgroundColor: '#122F45',
    borderColor: '#122F45',
  },
  zoomCloseBtn: {
    position: 'absolute',
    top: 52,
    right: 16,
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: 'rgba(255, 255, 255, 0.92)',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.1)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  zoomBottomCenter: {
    position: 'absolute',
    bottom: 34,
    left: 16,
    right: 16,
    alignItems: 'center',
  },
});
