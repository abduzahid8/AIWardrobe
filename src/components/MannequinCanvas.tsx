import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ActivityIndicator, Animated, Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import { ExpoImage as MediaImage } from './MediaImage';
import useAuthStore from '../../store/auth';
import { isTryOnResult, optionalViewUrls, resolveMannequin, viewUrls } from '../services/mannequinService';
import { bucketForFit, readFit, validSpec } from '../services/mannequinFit';
import type { BodySpec3D, MannequinViews, TryOnMode } from '../types/mannequin';

const coreAngles = ['frontUrl', 'left34Url', 'right34Url'] as const;
const extraAngles = ['sideUrl', 'backUrl'] as const;
type Angle = keyof MannequinViews;

interface Props {
  mannequinSpec: BodySpec3D;
  mode?: TryOnMode;
  personPhotoUri?: string | null;
  compositeUri?: string | null;
  testID?: string;
  width?: number;
  height?: number;
  prefetchFit?: boolean;
  isBusy?: boolean;
  busyLabel?: string;
  elapsedSeconds?: number;
  isSaving?: boolean;
  isSaved?: boolean;
  isSharing?: boolean;
  onSaveLook?: () => void;
  onShareLook?: () => void;
  onPickPhoto?: () => void;
  onTakePhoto?: () => void;
}

function Pill({
  label,
  selected,
  onPress,
  id,
}: {
  label: string;
  selected: boolean;
  onPress: () => void;
  id: string;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ selected }}
      testID={id}
      onPress={onPress}
      style={[styles.pill, selected && styles.active]}
    >
      <Text style={[styles.label, selected && styles.selected]}>{label}</Text>
    </Pressable>
  );
}

export default function MannequinCanvas({
  mannequinSpec: spec,
  mode = 'studio',
  personPhotoUri,
  compositeUri,
  width = 320,
  height = 400,
  testID = 'mannequinCanvas',
  prefetchFit,
  isBusy = false,
  busyLabel,
  elapsedSeconds = 0,
  isSaving = false,
  isSaved = false,
  isSharing = false,
  onSaveLook,
  onShareLook,
  onPickPhoto,
  onTakePhoto,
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
  const fade = useRef(new Animated.Value(0)).current;
  const pulse = useRef(new Animated.Value(0.45)).current;
  const headers = useMemo(() => ({ Authorization: 'Bearer ' + token }), [token]);

  const trusted = !!owner && resolved?.owner === owner;
  useEffect(() => {
    if (mode !== 'studio' || !owner || !id || trusted) return;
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
  }, [mode, owner, id, trusted, retry]);

  const views = useMemo(() => {
    if (mode !== 'studio' || !trusted || !id) return undefined;
    if (resolved?.id === id) return resolved.views;
    const base = viewUrls(id);
    if (id.startsWith('m_') && (resolved?.views.sideUrl || resolved?.views.backUrl)) {
      const extras = optionalViewUrls(id);
      return {
        ...base,
        ...(resolved.views.sideUrl ? { sideUrl: extras.sideUrl } : {}),
        ...(resolved.views.backUrl ? { backUrl: extras.backUrl } : {}),
      };
    }
    return base;
  }, [mode, trusted, id, resolved]);

  const availableAngles = useMemo(
    () => [
      ...coreAngles,
      ...extraAngles.filter((key) => Boolean(views?.[key])),
    ],
    [views]
  );
  const effectiveAngle: Angle = views?.[angle] ? angle : 'frontUrl';
  const bare = mode === 'studio' ? views?.[effectiveAngle] : personPhotoUri || undefined;
  const canShowResult = mode === 'personal' ? !!personPhotoUri : trusted;
  const result = compositeUri && token && canShowResult && isTryOnResult(compositeUri, id) ? compositeUri : '';

  useEffect(() => {
    if (result) setAngle('frontUrl');
    setDressed(!!result);
    setReady('');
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
      pulse.setValue(0.45);
      return;
    }
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, { toValue: 0.9, duration: 800, useNativeDriver: true }),
        Animated.timing(pulse, { toValue: 0.45, duration: 800, useNativeDriver: true }),
      ])
    );
    loop.start();
    return () => loop.stop();
  }, [isBusy, pulse]);

  useEffect(() => {
    if (mode !== 'studio' || !prefetchFit || !id || !trusted || !token || !bare || loaded !== bare) return;
    const timer = setTimeout(() => {
      const fit = readFit(id);
      const other = fit.genderModel === 'female' ? 'male' : 'female';
      const urls = [viewUrls(bucketForFit({ ...fit, genderModel: other })).frontUrl];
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
      void MediaImage.prefetch(urls, { headers, cachePolicy: 'memory' }).catch(() => undefined);
    }, 280);
    return () => clearTimeout(timer);
  }, [mode, id, bare, loaded, trusted, prefetchFit, token, headers, effectiveAngle]);

  const studioError = mode === 'studio' && (!id || !token || failed === id || (!!bare && failed === bare));
  const showDressedActions = !!result && failed !== result && ready === result;

  return (
    <View testID={testID} style={styles.wrap}>
      <View style={[styles.studioCard, { width }]}>
        <View style={[styles.photo, { width, height }]}>
        {mode === 'personal' && !personPhotoUri ? (
          <View style={styles.placeholder} testID="personalPhotoPlaceholder">
            <View style={styles.placeholderIcon}>
              <Ionicons name="person-circle-outline" size={44} color="#173A55" />
            </View>
            <Text style={styles.placeholderTitle}>
              {t('mannequinTryOn.personalPhotoPlaceholderTitle')}
            </Text>
            <Text style={styles.placeholderHint}>
              {t('mannequinTryOn.personalPhotoPlaceholderHint')}
            </Text>
            <View style={styles.placeholderActions}>
              {onPickPhoto && (
                <Pressable style={styles.placeholderPrimary} testID="canvasPickPhotoBtn" onPress={onPickPhoto}>
                  <Ionicons name="image-outline" size={16} color="#FFF" />
                  <Text style={styles.placeholderPrimaryText}>{t('mannequinTryOn.choosePhoto')}</Text>
                </Pressable>
              )}
              {onTakePhoto && (
                <Pressable style={styles.placeholderOutline} testID="canvasTakePhotoBtn" onPress={onTakePhoto}>
                  <Ionicons name="camera-outline" size={16} color="#173A55" />
                  <Text style={styles.placeholderOutlineText}>{t('mannequinTryOn.camera')}</Text>
                </Pressable>
              )}
            </View>
          </View>
        ) : (
          <>
            {bare && token && !studioError && (
              <MediaImage
                key={bare + retry}
                testID={mode === 'personal' ? 'mannequinPersonalPhoto' : 'mannequinBare'}
                source={mode === 'personal' ? { uri: bare } : { uri: bare, headers }}
                style={StyleSheet.absoluteFill}
                contentFit="contain"
                cachePolicy="memory"
                transition={prefetchFit ? 0 : 100}
                onLoad={() => setLoaded(bare)}
                onError={() => setFailed(bare)}
              />
            )}
            {result && failed !== result && (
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
            )}
            {studioError ? (
              <Pressable
                testID="retryMannequin"
                onPress={() => {
                  setFailed('');
                  setResolved(undefined);
                  setRetry((n) => n + 1);
                }}
              >
                <Text style={styles.hint}>
                  {token ? t('mannequinTryOn.modelUnavailable') : t('mannequinTryOn.signInToView')}
                </Text>
              </Pressable>
            ) : (
              (!bare || loaded !== bare || (dressed && ready !== result)) && (
                <View style={styles.loading}>
                  <ActivityIndicator color="#243D55" />
                  <Text style={styles.hint}>
                    {dressed && ready !== result
                      ? t('mannequinTryOn.loadingResult')
                      : t('mannequinTryOn.loadingModel')}
                  </Text>
                </View>
              )
            )}
          </>
        )}

        {isBusy && !!busyLabel && (
          <Animated.View
            style={[styles.progressOverlay, { opacity: pulse }]}
            testID="drapeProgressOverlay"
          >
            <ActivityIndicator size="small" color="#FFF" />
            <Text style={styles.progressText}>{busyLabel}</Text>
            {elapsedSeconds > 0 && (
              <Text style={styles.progressTimer}>
                {t('mannequinTryOn.elapsedSeconds', { seconds: elapsedSeconds })}
              </Text>
            )}
          </Animated.View>
        )}
        </View>

        {showDressedActions && !isBusy && (
          <View testID="dressedActionTray" style={styles.actionTray}>
            <View style={styles.comparePill}>
              <Pressable
                testID="compareBare"
                accessibilityRole="button"
                accessibilityState={{ selected: !dressed }}
                onPress={() => setDressed(false)}
                style={[styles.compareOption, !dressed && styles.compareActive]}
              >
                <Text style={[styles.compareLabel, !dressed && styles.compareLabelActive]}>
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
                style={[styles.compareOption, dressed && styles.compareActive]}
              >
                <Text style={[styles.compareLabel, dressed && styles.compareLabelActive]}>
                  {t('mannequinTryOn.compareAfter')}
                </Text>
              </Pressable>
            </View>

            <View style={styles.floatingActions}>
              {onSaveLook && (
                <Pressable
                  testID="saveLookBtn"
                  accessibilityRole="button"
                  accessibilityLabel={t('mannequinTryOn.saveLook')}
                  disabled={isSaving}
                  onPress={onSaveLook}
                  style={[styles.actionChip, isSaved && styles.actionChipSaved]}
                >
                  {isSaving ? (
                    <ActivityIndicator size="small" color="#173A55" />
                  ) : (
                    <Ionicons
                      name={isSaved ? 'checkmark-circle' : 'download-outline'}
                      size={16}
                      color={isSaved ? '#156A43' : '#173A55'}
                    />
                  )}
                  <Text style={[styles.actionChipText, isSaved && styles.actionChipTextSaved]}>
                    {isSaved ? t('mannequinTryOn.savedLook') : t('mannequinTryOn.saveLook')}
                  </Text>
                </Pressable>
              )}
              {onShareLook && (
                <Pressable
                  testID="shareLookBtn"
                  accessibilityRole="button"
                  accessibilityLabel={t('mannequinTryOn.shareLook')}
                  disabled={isSharing}
                  onPress={onShareLook}
                  style={styles.actionChip}
                >
                  {isSharing ? (
                    <ActivityIndicator size="small" color="#173A55" />
                  ) : (
                    <Ionicons name="share-outline" size={16} color="#173A55" />
                  )}
                  <Text style={styles.actionChipText}>{t('mannequinTryOn.shareLook')}</Text>
                </Pressable>
              )}
            </View>
          </View>
        )}
      </View>

      {mode === 'studio' && (!dressed || !result) && (
        <View style={styles.row}>
          {availableAngles.map((key) => (
            <Pill
              key={key}
              id={'angle-' + key}
              label={t(`mannequinTryOn.angles.${key}`)}
              selected={effectiveAngle === key}
              onPress={() => {
                setDressed(false);
                setAngle(key);
              }}
            />
          ))}
        </View>
      )}

      {!!result && failed === result && (
        <Text style={styles.hint}>{t('mannequinTryOn.resultUnavailable')}</Text>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { alignItems: 'center', gap: 10 },
  studioCard: {
    backgroundColor: '#F4F5F7',
    borderRadius: 22,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: '#E6EBEF',
  },
  photo: {
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: '#F4F5F7',
    overflow: 'hidden',
  },
  loading: {
    backgroundColor: 'rgba(255,255,255,0.88)',
    borderRadius: 14,
    paddingHorizontal: 14,
    paddingVertical: 10,
    alignItems: 'center',
    gap: 6,
  },
  hint: { fontSize: 13, color: '#475F70', textAlign: 'center', paddingHorizontal: 14 },
  placeholder: {
    paddingHorizontal: 24,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
  },
  placeholderIcon: {
    width: 68,
    height: 68,
    borderRadius: 34,
    backgroundColor: '#E8EFF4',
    alignItems: 'center',
    justifyContent: 'center',
  },
  placeholderTitle: {
    fontSize: 16,
    fontWeight: '700',
    color: '#142F43',
    textAlign: 'center',
  },
  placeholderHint: {
    fontSize: 13,
    lineHeight: 18,
    color: '#52697B',
    textAlign: 'center',
  },
  placeholderActions: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 6,
  },
  placeholderPrimary: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#122F45',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 14,
  },
  placeholderPrimaryText: { color: '#FFF', fontSize: 13, fontWeight: '600' },
  placeholderOutline: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#FFF',
    borderWidth: 1,
    borderColor: '#CED8E0',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 14,
  },
  placeholderOutlineText: { color: '#173A55', fontSize: 13, fontWeight: '600' },
  progressOverlay: {
    position: 'absolute',
    bottom: 16,
    alignSelf: 'center',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: 'rgba(18, 47, 69, 0.9)',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 999,
  },
  progressText: { color: '#FFF', fontSize: 13, fontWeight: '600' },
  progressTimer: { color: '#CBD9E4', fontSize: 12, fontWeight: '600' },
  actionTray: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 10,
    backgroundColor: '#FFFFFF',
    borderTopWidth: 1,
    borderTopColor: '#E6EBEF',
  },
  comparePill: {
    flexDirection: 'row',
    backgroundColor: '#EDF1F4',
    borderRadius: 999,
    padding: 3,
  },
  compareOption: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 999,
  },
  compareActive: {
    backgroundColor: '#122F45',
  },
  compareLabel: { fontSize: 12, fontWeight: '600', color: '#3E5566' },
  compareLabelActive: { color: '#FFF' },
  floatingActions: {
    flexDirection: 'row',
    gap: 6,
  },
  actionChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: '#F2F5F7',
    paddingHorizontal: 11,
    paddingVertical: 7,
    borderRadius: 999,
  },
  actionChipSaved: {
    backgroundColor: '#EAF7F0',
  },
  actionChipText: { fontSize: 12, fontWeight: '600', color: '#173A55' },
  actionChipTextSaved: { color: '#156A43' },
  row: { flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'center', gap: 6 },
  pill: {
    backgroundColor: '#EEF2F5',
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  active: { backgroundColor: '#122F45' },
  label: { color: '#334C5E', fontSize: 12, fontWeight: '600' },
  selected: { color: 'white' },
});
