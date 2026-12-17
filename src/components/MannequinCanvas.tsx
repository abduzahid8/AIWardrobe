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
import type { BodySpec3D, MannequinViews } from '../types/mannequin';

const coreAngles = ['frontUrl', 'left34Url', 'right34Url'] as const;
const extraAngles = ['sideUrl', 'backUrl'] as const;
type Angle = keyof MannequinViews;

interface Props {
  mannequinSpec: BodySpec3D;
  compositeUri?: string | null;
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
  const [angle, setAngle] = useState<Angle>('frontUrl');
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
    if (resolved?.id === id) return resolved.views;
    const base = viewUrls(id);
    if (resolved?.views.sideUrl || resolved?.views.backUrl) {
      const extras = optionalViewUrls(id);
      return {
        ...base,
        ...(resolved.views.sideUrl ? { sideUrl: extras.sideUrl } : {}),
        ...(resolved.views.backUrl ? { backUrl: extras.backUrl } : {}),
      };
    }
    return base;
  }, [trusted, id, resolved]);

  const availableAngles = useMemo(
    () => [...coreAngles, ...extraAngles.filter((key) => Boolean(views?.[key]))],
    [views]
  );
  const effectiveAngle: Angle = views?.[angle] ? angle : 'frontUrl';
  const bare = views?.[effectiveAngle];
  const result = compositeUri && token && trusted && isTryOnResult(compositeUri, id) ? compositeUri : '';

  useEffect(() => {
    if (result) setAngle('frontUrl');
    setDressed(!!result);
    setReady('');
    setZoomOpen(false);
    fade.setValue(0);
  }, [fade, result]);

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
  const showDressedActions = !!result && failed !== result && ready === result;

  return (
    <View testID={testID} style={styles.wrap}>
      <View style={[styles.studioCard, { width, height }]}>
        <View style={styles.stageFrame}>
          {!studioError && ((bare && loaded === bare) || (showDressedActions && dressed)) && (
            <View pointerEvents="none" style={styles.floorShadow} />
          )}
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
          {result && failed !== result && (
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
            (!bare || loaded !== bare || (dressed && ready !== result)) && (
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
            <Pressable
              testID="expandZoomBtn"
              accessibilityRole="button"
              accessibilityLabel={t('mannequinTryOn.zoomInspect')}
              onPress={() => setZoomOpen(true)}
              style={styles.floatingTopLeft}
            >
              <Ionicons name="expand-outline" size={17} color="#122F45" />
            </Pressable>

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

            <View testID="dressedActionTray" style={styles.bottomFloorCenter}>
              <View style={styles.glassPill}>
                <Pressable
                  testID="compareBare"
                  accessibilityRole="button"
                  accessibilityState={{ selected: !dressed }}
                  onPress={() => setDressed(false)}
                  style={[styles.pillOption, !dressed && styles.pillOptionActive]}
                >
                  <Text style={[styles.pillText, !dressed && styles.pillTextActive]}>
                    {t('mannequinTryOn.compareBefore')}
                  </Text>
                </Pressable>
                <Pressable
                  testID="compareDressed"
                  accessibilityRole="button"
                  accessibilityState={{ selected: dressed }}
                  onPress={() => {
                    setAngle('frontUrl');
                    setDressed(true);
                  }}
                  style={[styles.pillOption, dressed && styles.pillOptionActive]}
                >
                  <Text style={[styles.pillText, dressed && styles.pillTextActive]}>
                    {t('mannequinTryOn.compareAfter')}
                  </Text>
                </Pressable>
              </View>
            </View>
          </>
        )}

        {(!result || failed === result) && !isBusy && !studioError && (
          <View style={styles.bottomFloorCenter}>
            <View style={styles.glassPill}>
              {availableAngles.map((key) => {
                const selected = effectiveAngle === key;
                return (
                  <Pressable
                    key={key}
                    testID={'angle-' + key}
                    accessibilityRole="button"
                    accessibilityState={{ selected }}
                    onPress={() => {
                      setDressed(false);
                      setAngle(key);
                    }}
                    style={[styles.pillOption, selected && styles.pillOptionActive]}
                  >
                    <Text style={[styles.pillText, selected && styles.pillTextActive]}>
                      {t(`mannequinTryOn.angles.${key}`)}
                    </Text>
                  </Pressable>
                );
              })}
            </View>
          </View>
        )}
      </View>

      {!!result && failed === result && (
        <Text style={styles.hint}>{t('mannequinTryOn.resultUnavailable')}</Text>
      )}

      {!!result && failed !== result && (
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
              <MediaImage
                testID="zoomedMannequinImage"
                source={{ uri: result, headers }}
                style={{ width: windowWidth, height: Math.round(windowHeight * 0.86) }}
                contentFit="contain"
                cachePolicy="memory"
              />
            </ScrollView>
            <Pressable
              testID="closeZoomModalBtn"
              accessibilityRole="button"
              accessibilityLabel={t('mannequinTryOn.closeZoom')}
              onPress={() => setZoomOpen(false)}
              style={styles.zoomCloseBtn}
            >
              <Ionicons name="close" size={22} color="#102A40" />
            </Pressable>
          </View>
        </Modal>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { alignItems: 'center' },
  studioCard: {
    backgroundColor: '#ECEEF0',
    borderRadius: 28,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.06)',
    position: 'relative',
  },
  stageFrame: {
    flex: 1,
    paddingTop: 6,
    paddingBottom: 42,
    justifyContent: 'center',
    alignItems: 'center',
  },
  stageImage: {
    position: 'absolute',
    top: 6,
    bottom: 42,
    left: 4,
    right: 4,
  },
  floorShadow: {
    position: 'absolute',
    bottom: 42,
    alignSelf: 'center',
    width: '42%',
    height: 10,
    borderRadius: 999,
    backgroundColor: 'rgba(18, 47, 69, 0.08)',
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
    backgroundColor: 'rgba(236, 238, 240, 0.28)',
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
  floatingTopLeft: {
    position: 'absolute',
    top: 12,
    left: 12,
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: 'rgba(255, 255, 255, 0.86)',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.08)',
    alignItems: 'center',
    justifyContent: 'center',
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
    backgroundColor: '#ECEEF0',
    position: 'relative',
  },
  zoomContent: {
    flexGrow: 1,
    justifyContent: 'center',
    alignItems: 'center',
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
});
