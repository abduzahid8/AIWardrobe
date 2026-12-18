/**
 * Personal measurements are independent of visual mannequin settings.
 * Photo analysis is opt-in and cannot enable source-photo retention.
 * Cloud writes are restricted to the signed-in user's active profile.
 */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import * as Haptics from 'expo-haptics';
import { useTranslation } from 'react-i18next';
import { useNavigation } from '@react-navigation/native';
import type { NativeStackNavigationProp } from '@react-navigation/native-stack';
import { useBodyProfileStore, selectActiveProfile } from '../store/bodyProfileStore';
import type { BodyProfile, BodyProfileSource, GenderOption } from '../src/types/bodyProfile';
import type { BodySpec3D } from '../src/types/mannequin';
import type { RootStackParamList } from '../navigation/types';
import useAuthStore from '../store/auth';
import MannequinCanvas from '../src/components/MannequinCanvas';
import MannequinFitControls from '../src/components/MannequinFitControls';
import { adjustFit, coerceMaleSpec, manualSpec, readFit } from '../src/services/mannequinFit';
import { restoreMannequin, syncProfile } from '../src/services/mannequinProfile';

type PresetBodyTypeId = 'ectomorph' | 'average' | 'mesomorph' | 'endomorph';

const PRESET_SILHOUETTES: readonly {
  id: PresetBodyTypeId;
  shouldersWidth: number;
  waistWidth: number;
  hipsWidth: number;
  torsoHeight: number;
}[] = [
  { id: 'ectomorph', shouldersWidth: 16, waistWidth: 12, hipsWidth: 13, torsoHeight: 16 },
  { id: 'average', shouldersWidth: 20, waistWidth: 16, hipsWidth: 17, torsoHeight: 16 },
  { id: 'mesomorph', shouldersWidth: 24, waistWidth: 15, hipsWidth: 16, torsoHeight: 16 },
  { id: 'endomorph', shouldersWidth: 24, waistWidth: 24, hipsWidth: 22, torsoHeight: 16 },
];

const BUILD_INDEX_TO_TYPE: readonly PresetBodyTypeId[] = [
  'ectomorph',
  'average',
  'mesomorph',
  'endomorph',
];

const HEIGHT_SOURCES: readonly BodyProfileSource[] = [
  'apple_measure',
  'manual',
  'photo_mannequin_v1',
];

const MEASUREMENT_FIELDS = [
  { key: 'shoulderWidth', labelKey: 'shoulderWidth' },
  { key: 'chest', labelKey: 'chest' },
  { key: 'waist', labelKey: 'waist' },
  { key: 'hips', labelKey: 'hips' },
  { key: 'armLength', labelKey: 'armLength' },
  { key: 'inseam', labelKey: 'inseam' },
  { key: 'footLength', labelKey: 'footLength' },
] as const;

type MeasurementKey = (typeof MEASUREMENT_FIELDS)[number]['key'];

const SilhouetteGlyph: React.FC<{
  shouldersWidth: number;
  waistWidth: number;
  hipsWidth: number;
  torsoHeight: number;
  active: boolean;
}> = ({ shouldersWidth, waistWidth, hipsWidth, torsoHeight, active }) => {
  const fill = active ? '#122F45' : '#637B8C';
  return (
    <View style={styles.glyphWrap} pointerEvents="none">
      <View style={[styles.glyphHead, { backgroundColor: fill }]} />
      <View style={[styles.glyphNeck, { backgroundColor: fill }]} />
      <View
        style={[
          styles.glyphShoulders,
          { width: shouldersWidth, backgroundColor: fill },
        ]}
      />
      <View
        style={[
          styles.glyphTorso,
          { width: waistWidth, height: Math.round(torsoHeight * 0.5), backgroundColor: fill },
        ]}
      />
      <View
        style={[
          styles.glyphHips,
          { width: hipsWidth, height: Math.round(torsoHeight * 0.5), backgroundColor: fill },
        ]}
      />
    </View>
  );
};

const BodyProfileScreen: React.FC = () => {
  const { t } = useTranslation();
  const nav = useNavigation<NativeStackNavigationProp<RootStackParamList>>();
  const { width: windowWidth, height: windowHeight } = useWindowDimensions();
  const user = useAuthStore((s: ReturnType<typeof useAuthStore.getState>) => s.user);

  const stored = useBodyProfileStore(selectActiveProfile);
  const activeProfile = stored?.userId === user?.id ? stored : undefined;
  const createProfile = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.createProfile);
  const updateProfile = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.updateProfile);
  const setHeight = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setHeight);
  const setWeight = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setWeight);
  const setBodyType = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setBodyType);
  const setGender = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setGender);
  const setMeasurement = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setMeasurement);
  const setMannequinSpec = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setMannequinSpec);

  const heightInputRef = useRef<React.ComponentRef<typeof TextInput>>(null);
  const weightInputRef = useRef<React.ComponentRef<typeof TextInput>>(null);

  const [heightCm, setHeightCmLocal] = useState('');
  const [weight, setWeightLocal] = useState('70');
  const [bodyType, setBodyTypeLocal] = useState<PresetBodyTypeId>('average');
  const gender: GenderOption = 'male';
  const [heightSource, setHeightSourceLocal] = useState<BodyProfileSource>('manual');
  const [derivedSpec, setDerivedSpec] = useState<BodySpec3D | null>(null);
  const [focusedMetric, setFocusedMetric] = useState<'height' | 'weight' | null>(null);
  const [moreExpanded, setMoreExpanded] = useState(false);
  const [measurements, setMeasurements] = useState<Record<MeasurementKey, string>>({
    shoulderWidth: '',
    chest: '',
    waist: '',
    hips: '',
    armLength: '',
    inseam: '',
    footLength: '',
  });
  const [retainMesh, setRetainMesh] = useState(true);
  const [saving, setSaving] = useState(false);

  // Hydrate local state from active profile
  useEffect(() => {
    if (!activeProfile) return;
    setHeightCmLocal(activeProfile.heightConfirmed === false ? '' : String(activeProfile.height.valueCm));
    setWeightLocal(activeProfile.weightKg != null ? String(activeProfile.weightKg) : '70');
    const bt = activeProfile.bodyType;
    setBodyTypeLocal(
      bt === 'ectomorph' || bt === 'average' || bt === 'mesomorph' || bt === 'endomorph'
        ? bt
        : 'average'
    );
    setHeightSourceLocal(activeProfile.height.source);
    const m = activeProfile.measurements || {};
    setMeasurements({
      shoulderWidth: m.shoulderWidth ? String(m.shoulderWidth.valueCm) : '',
      chest: m.chest ? String(m.chest.valueCm) : '',
      waist: m.waist ? String(m.waist.valueCm) : '',
      hips: m.hips ? String(m.hips.valueCm) : '',
      armLength: m.armLength ? String(m.armLength.valueCm) : '',
      inseam: m.inseam ? String(m.inseam.valueCm) : '',
      footLength: m.footLength ? String(m.footLength.valueCm) : '',
    });
    setRetainMesh(activeProfile.privacy?.retainMesh ?? true);
  }, [activeProfile?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (user?.id && !activeProfile) void restoreMannequin(user.id).catch(() => undefined);
  }, [user?.id, activeProfile]);

  // Keep the preview in sync on same-profile edits without resetting unsaved form values.
  useEffect(() => {
    setDerivedSpec(coerceMaleSpec(activeProfile?.mannequinSpec));
  }, [activeProfile?.id, activeProfile?.mannequinSpec]);

  const previewSpec = useMemo(
    () => derivedSpec ?? manualSpec('male', bodyType, parseFloat(heightCm)),
    [derivedSpec, heightCm, bodyType]
  );

  const stageWidth = Math.max(280, windowWidth - 24);
  const stageHeight = Math.round(Math.min(windowHeight * 0.43, Math.max(300, windowHeight * 0.40)));

  const filledMeasurementsCount = useMemo(
    () =>
      MEASUREMENT_FIELDS.reduce((count, field) => {
        const val = measurements[field.key].trim();
        return val.length > 0 && !Number.isNaN(parseFloat(val)) ? count + 1 : count;
      }, 0),
    [measurements]
  );

  const handleHeightChange = useCallback(
    (text: string) => {
      setHeightCmLocal(text);
      const parsed = parseFloat(text);
      if (!Number.isNaN(parsed) && parsed >= 80 && parsed <= 250) {
        const heightTier = parsed < 165 ? 0 : parsed > 185 ? 2 : 1;
        const baseSpec = derivedSpec ?? manualSpec('male', bodyType, parsed);
        setDerivedSpec(adjustFit(baseSpec, { height: heightTier }));
      }
    },
    [derivedSpec, bodyType]
  );

  const handleSelectPreset = useCallback(
    (btId: PresetBodyTypeId) => {
      setBodyTypeLocal(btId);
      const parsedHeight = parseFloat(heightCm);
      const targetFit = readFit(manualSpec('male', btId, parsedHeight).mannequinBucketId);
      setDerivedSpec(
        adjustFit(previewSpec, {
          shoulders: targetFit.shoulders,
          taper: targetFit.taper,
          build: targetFit.build,
        })
      );
      void Haptics.selectionAsync?.().catch(() => undefined);
    },
    [heightCm, previewSpec]
  );

  const handleFitChange = useCallback((nextSpec: BodySpec3D) => {
    setDerivedSpec(nextSpec);
    const { build } = readFit(nextSpec.mannequinBucketId);
    const aligned = BUILD_INDEX_TO_TYPE[build] ?? 'average';
    setBodyTypeLocal(aligned);
  }, []);

  const handleTryOn = useCallback(() => {
    if (
      activeProfile &&
      previewSpec.mannequinBucketId !== activeProfile.mannequinSpec?.mannequinBucketId
    ) {
      setMannequinSpec(activeProfile.id, previewSpec);
    }
    nav.navigate('MannequinTryOn', { sourceScreen: 'BodyProfile' });
  }, [activeProfile, previewSpec, setMannequinSpec, nav]);

  const onSave = useCallback(async () => {
    if (!user?.id) {
      Alert.alert(t('common.error'), t('bodyProfile.errors.notSignedIn'));
      return;
    }
    const h = parseFloat(heightCm);
    const w = parseFloat(weight);
    if (Number.isNaN(h) || h < 80 || h > 250) {
      Alert.alert(t('common.error'), t('bodyProfile.errors.invalidHeight'));
      return;
    }
    if (Number.isNaN(w) || w < 20 || w > 300) {
      Alert.alert(t('common.error'), t('bodyProfile.errors.invalidWeight'));
      return;
    }

    setSaving(true);
    try {
      let profile: BodyProfile | undefined = activeProfile;
      if (!profile) {
        profile = createProfile(user.id);
      }
      useBodyProfileStore.getState().setActive(profile.id);
      setHeight(profile.id, h, heightSource);
      setWeight(profile.id, w);
      setBodyType(profile.id, bodyType);
      setGender(profile.id, gender);
      for (const field of MEASUREMENT_FIELDS) {
        const v = measurements[field.key];
        if (v && !Number.isNaN(parseFloat(v))) {
          setMeasurement(profile.id, field.key, parseFloat(v));
        }
      }
      updateProfile(profile.id, {
        privacy: { retainSourcePhoto: false, retainMesh },
        mannequinSpec: previewSpec,
      });

      const synced = await syncProfile(profile.id, true);
      Alert.alert(
        synced === 'synced'
          ? t('bodyProfile.saved')
          : t('bodyProfile.errors.savedLocalOnly')
      );
      nav.goBack();
    } catch {
      Alert.alert(t('common.error'), t('bodyProfile.errors.saveFailed'));
    } finally {
      setSaving(false);
    }
  }, [
    user,
    activeProfile,
    heightCm,
    weight,
    heightSource,
    bodyType,
    gender,
    measurements,
    retainMesh,
    previewSpec,
    t,
    nav,
    createProfile,
    setHeight,
    setWeight,
    setBodyType,
    setGender,
    setMeasurement,
    updateProfile,
  ]);

  return (
    <SafeAreaView style={styles.container}>
      {/* Top Bar (44pt) */}
      <View style={styles.header}>
        <Pressable
          testID="bodyProfileBack"
          accessibilityRole="button"
          accessibilityLabel={t('common.back')}
          style={styles.headerIconBtn}
          onPress={() => nav.goBack()}
          hitSlop={10}
        >
          <Ionicons name="chevron-back" size={22} color="#102A40" />
        </Pressable>
        <Text style={styles.headerTitle} numberOfLines={1}>
          {t('bodyProfile.title')}
        </Text>
        <View style={styles.headerSpacer} />
      </View>

      <KeyboardAvoidingView
        style={styles.flexOne}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      >
        <ScrollView
          style={styles.flexOne}
          keyboardShouldPersistTaps="handled"
          contentContainerStyle={styles.scrollContent}
          showsVerticalScrollIndicator={false}
        >
          {/* Hero 3D Mannequin Stage */}
          <View style={styles.heroStage}>
            <MannequinCanvas
              testID="bodyProfileMannequinCanvas"
              mannequinSpec={previewSpec}
              width={stageWidth}
              height={stageHeight}
              prefetchFit
            />
          </View>

          {/* 2-Column Visual Height & Weight Metric Cards */}
          <View style={styles.metricsRow}>
            <Pressable
              style={[
                styles.metricCard,
                focusedMetric === 'height' && styles.metricCardFocused,
              ]}
              onPress={() => heightInputRef.current?.focus()}
            >
              <View style={styles.metricHeader}>
                <Ionicons name="resize-outline" size={16} color="#47667B" />
                <Text style={styles.metricLabel} numberOfLines={1}>
                  {t('bodyProfile.height')}
                </Text>
              </View>
              <View style={styles.metricInputRow}>
                <TextInput
                  ref={heightInputRef}
                  style={styles.metricInput}
                  testID="bodyProfileHeight"
                  value={heightCm}
                  keyboardType="numeric"
                  onChangeText={handleHeightChange}
                  onFocus={() => setFocusedMetric('height')}
                  onBlur={() => setFocusedMetric((prev) => (prev === 'height' ? null : prev))}
                  placeholder="175"
                  placeholderTextColor="#9FB0BE"
                />
                <Text style={styles.metricUnit}>{t('bodyProfile.units.cm')}</Text>
              </View>
            </Pressable>

            <Pressable
              style={[
                styles.metricCard,
                focusedMetric === 'weight' && styles.metricCardFocused,
              ]}
              onPress={() => weightInputRef.current?.focus()}
            >
              <View style={styles.metricHeader}>
                <Ionicons name="speedometer-outline" size={16} color="#47667B" />
                <Text style={styles.metricLabel} numberOfLines={1}>
                  {t('bodyProfile.weight')}
                </Text>
              </View>
              <View style={styles.metricInputRow}>
                <TextInput
                  ref={weightInputRef}
                  style={styles.metricInput}
                  testID="bodyProfileWeight"
                  value={weight}
                  keyboardType="numeric"
                  onChangeText={setWeightLocal}
                  onFocus={() => setFocusedMetric('weight')}
                  onBlur={() => setFocusedMetric((prev) => (prev === 'weight' ? null : prev))}
                  placeholder="70"
                  placeholderTextColor="#9FB0BE"
                />
                <Text style={styles.metricUnit}>{t('bodyProfile.units.kg')}</Text>
              </View>
            </Pressable>
          </View>

          {/* 4 Visual Silhouette Preset Cards */}
          <View style={styles.presetRow}>
            {PRESET_SILHOUETTES.map((preset) => {
              const isActive = bodyType === preset.id;
              return (
                <Pressable
                  key={preset.id}
                  testID={`bodyTypePreset-${preset.id}`}
                  accessibilityRole="button"
                  accessibilityState={{ selected: isActive }}
                  onPress={() => handleSelectPreset(preset.id)}
                  style={[styles.presetCard, isActive && styles.presetCardActive]}
                >
                  <SilhouetteGlyph
                    shouldersWidth={preset.shouldersWidth}
                    waistWidth={preset.waistWidth}
                    hipsWidth={preset.hipsWidth}
                    torsoHeight={preset.torsoHeight}
                    active={isActive}
                  />
                  <Text
                    style={[styles.presetLabel, isActive && styles.presetLabelActive]}
                    numberOfLines={1}
                  >
                    {t(`bodyProfile.bodyTypes.${preset.id}`)}
                  </Text>
                </Pressable>
              );
            })}
          </View>

          {/* Fine-Tune Proportions Card */}
          <View style={styles.proportionsCard}>
            <Text style={styles.proportionsTitle}>{t('bodyProfile.proportionsTitle')}</Text>
            <MannequinFitControls spec={previewSpec} onChange={handleFitChange} />
          </View>

          {/* Collapsible "Exact measurements" Accordion */}
          <View style={styles.accordionCard}>
            <Pressable
              testID="bodyProfileMoreToggle"
              accessibilityRole="button"
              accessibilityState={{ expanded: moreExpanded }}
              style={styles.accordionHeader}
              onPress={() => setMoreExpanded((prev) => !prev)}
            >
              <View style={styles.accordionHeaderLeft}>
                <Ionicons name="options-outline" size={18} color="#102A40" />
                <Text style={styles.accordionTitle}>{t('bodyProfile.moreDetails')}</Text>
              </View>
              <View style={styles.accordionHeaderRight}>
                {filledMeasurementsCount > 0 && (
                  <View style={styles.countPill}>
                    <Text style={styles.countPillText}>
                      {filledMeasurementsCount}/{MEASUREMENT_FIELDS.length}
                    </Text>
                  </View>
                )}
                <Ionicons
                  name={moreExpanded ? 'chevron-up' : 'chevron-down'}
                  size={18}
                  color="#47667B"
                />
              </View>
            </Pressable>

            {moreExpanded && (
              <View testID="bodyProfileMoreContent" style={styles.accordionBody}>
                <View style={styles.measurementGrid}>
                  {MEASUREMENT_FIELDS.map((field) => (
                    <View key={field.key} style={styles.measurementCell}>
                      <Text style={styles.measurementLabel} numberOfLines={1}>
                        {t(`bodyProfile.${field.labelKey}`)}
                      </Text>
                      <View style={styles.measurementInputWrap}>
                        <TextInput
                          style={styles.measurementInput}
                          value={measurements[field.key]}
                          keyboardType="numeric"
                          onChangeText={(v) =>
                            setMeasurements((prev) => ({ ...prev, [field.key]: v }))
                          }
                          placeholder="—"
                          placeholderTextColor="#9FB0BE"
                        />
                        <Text style={styles.measurementUnit}>{t('bodyProfile.units.cm')}</Text>
                      </View>
                    </View>
                  ))}
                </View>

                <View style={styles.sourceSegmentRow}>
                  {HEIGHT_SOURCES.map((srcId) => {
                    const isActive = heightSource === srcId;
                    return (
                      <Pressable
                        key={srcId}
                        accessibilityRole="button"
                        accessibilityState={{ selected: isActive }}
                        onPress={() => setHeightSourceLocal(srcId)}
                        style={[styles.sourcePill, isActive && styles.sourcePillActive]}
                      >
                        <Text
                          style={[styles.sourcePillText, isActive && styles.sourcePillTextActive]}
                          numberOfLines={1}
                        >
                          {t(`bodyProfile.sourceShort.${srcId}`)}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>

                <View style={styles.privacyRow}>
                  <Text style={styles.privacyLabel} numberOfLines={1}>
                    {t('bodyProfile.privacyRetainMesh')}
                  </Text>
                  <Switch
                    value={retainMesh}
                    onValueChange={setRetainMesh}
                    trackColor={{ false: '#DCE4EA', true: '#122F45' }}
                    thumbColor="#FFFFFF"
                    accessibilityLabel={t('bodyProfile.privacyRetainMesh')}
                  />
                </View>
              </View>
            )}
          </View>
        </ScrollView>

        {/* Sticky Bottom Dual Action Bar */}
        <View style={styles.footerBar}>
          <Pressable
            testID="bodyProfileTryOnBtn"
            accessibilityRole="button"
            style={styles.tryOnBtn}
            onPress={handleTryOn}
          >
            <Ionicons name="shirt-outline" size={18} color="#122F45" />
            <Text style={styles.tryOnBtnLabel} numberOfLines={1}>
              {t('bodyProfile.tryOnShort')}
            </Text>
          </Pressable>

          <Pressable
            testID="bodyProfileSave"
            accessibilityRole="button"
            style={[styles.saveBtn, saving && styles.saveBtnDisabled]}
            onPress={onSave}
            disabled={saving}
          >
            {saving ? (
              <ActivityIndicator color="#FFFFFF" />
            ) : (
              <Text style={styles.saveLabel} numberOfLines={1}>
                {t('bodyProfile.saveShort')}
              </Text>
            )}
          </Pressable>
        </View>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#FFFFFF' },
  flexOne: { flex: 1 },
  header: {
    height: 44,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
  },
  headerIconBtn: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: '#F2F5F7',
    alignItems: 'center',
    justifyContent: 'center',
  },
  headerTitle: {
    fontSize: 18,
    fontWeight: '700',
    color: '#102A40',
    letterSpacing: -0.3,
  },
  headerSpacer: {
    width: 40,
    height: 40,
  },
  scrollContent: {
    paddingHorizontal: 12,
    paddingTop: 4,
    paddingBottom: 24,
    gap: 14,
  },
  heroStage: {
    alignItems: 'center',
  },
  metricsRow: {
    flexDirection: 'row',
    gap: 10,
    paddingHorizontal: 4,
  },
  metricCard: {
    flex: 1,
    backgroundColor: '#F7F9FA',
    borderRadius: 18,
    borderWidth: 1,
    borderColor: '#E5ECF0',
    paddingHorizontal: 14,
    paddingVertical: 12,
    gap: 6,
  },
  metricCardFocused: {
    backgroundColor: '#FFFFFF',
    borderColor: '#122F45',
  },
  metricHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  metricLabel: {
    fontSize: 13,
    fontWeight: '600',
    color: '#47667B',
  },
  metricInputRow: {
    flexDirection: 'row',
    alignItems: 'baseline',
    gap: 6,
  },
  metricInput: {
    fontSize: 24,
    fontWeight: '700',
    color: '#102A40',
    fontVariant: ['tabular-nums'],
    paddingVertical: 0,
    minWidth: 48,
  },
  metricUnit: {
    fontSize: 14,
    fontWeight: '600',
    color: '#637B8C',
  },
  presetRow: {
    flexDirection: 'row',
    gap: 8,
    paddingHorizontal: 4,
  },
  presetCard: {
    flex: 1,
    backgroundColor: '#F7F9FA',
    borderRadius: 16,
    borderWidth: 1,
    borderColor: '#E5ECF0',
    paddingVertical: 10,
    paddingHorizontal: 6,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  presetCardActive: {
    backgroundColor: '#FFFFFF',
    borderColor: '#122F45',
    borderWidth: 1.5,
  },
  glyphWrap: {
    height: 30,
    alignItems: 'center',
    justifyContent: 'center',
  },
  glyphHead: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  glyphNeck: {
    width: 2,
    height: 2,
    marginTop: 1,
  },
  glyphShoulders: {
    height: 4,
    borderRadius: 2,
  },
  glyphTorso: {
    borderBottomLeftRadius: 2,
    borderBottomRightRadius: 2,
  },
  glyphHips: {
    borderRadius: 2,
    marginTop: 1,
  },
  presetLabel: {
    fontSize: 12,
    fontWeight: '600',
    color: '#47667B',
  },
  presetLabelActive: {
    color: '#122F45',
    fontWeight: '700',
  },
  proportionsCard: {
    marginHorizontal: 4,
    backgroundColor: '#FFFFFF',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: '#E6EDF2',
    padding: 16,
    gap: 12,
  },
  proportionsTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: '#102A40',
  },
  accordionCard: {
    marginHorizontal: 4,
    backgroundColor: '#F7F9FA',
    borderRadius: 18,
    borderWidth: 1,
    borderColor: '#E5ECF0',
    overflow: 'hidden',
  },
  accordionHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 14,
    paddingVertical: 14,
  },
  accordionHeaderLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  accordionTitle: {
    fontSize: 14,
    fontWeight: '600',
    color: '#102A40',
  },
  accordionHeaderRight: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  countPill: {
    backgroundColor: '#E5ECF0',
    borderRadius: 999,
    paddingHorizontal: 8,
    paddingVertical: 2,
  },
  countPillText: {
    fontSize: 11,
    fontWeight: '700',
    color: '#122F45',
    fontVariant: ['tabular-nums'],
  },
  accordionBody: {
    paddingHorizontal: 14,
    paddingBottom: 14,
    gap: 12,
  },
  measurementGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  measurementCell: {
    width: '48.5%',
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#E5ECF0',
    paddingHorizontal: 10,
    paddingVertical: 8,
    gap: 4,
  },
  measurementLabel: {
    fontSize: 12,
    fontWeight: '600',
    color: '#47667B',
  },
  measurementInputWrap: {
    flexDirection: 'row',
    alignItems: 'baseline',
    justifyContent: 'space-between',
    gap: 4,
  },
  measurementInput: {
    flex: 1,
    fontSize: 16,
    fontWeight: '700',
    color: '#102A40',
    fontVariant: ['tabular-nums'],
    paddingVertical: 0,
  },
  measurementUnit: {
    fontSize: 12,
    fontWeight: '600',
    color: '#637B8C',
  },
  sourceSegmentRow: {
    flexDirection: 'row',
    gap: 6,
  },
  sourcePill: {
    flex: 1,
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#E5ECF0',
    paddingVertical: 8,
    paddingHorizontal: 6,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sourcePillActive: {
    backgroundColor: '#122F45',
    borderColor: '#122F45',
  },
  sourcePillText: {
    fontSize: 12,
    fontWeight: '600',
    color: '#47667B',
  },
  sourcePillTextActive: {
    color: '#FFFFFF',
  },
  privacyRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
    paddingTop: 2,
  },
  privacyLabel: {
    flex: 1,
    fontSize: 13,
    fontWeight: '600',
    color: '#102A40',
  },
  footerBar: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    backgroundColor: '#FFFFFF',
    borderTopWidth: 1,
    borderTopColor: '#EDF1F4',
    paddingHorizontal: 16,
    paddingVertical: 12,
  },
  tryOnBtn: {
    height: 50,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingHorizontal: 18,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: '#D0DCE5',
    backgroundColor: '#F2F5F7',
  },
  tryOnBtnLabel: {
    fontSize: 15,
    fontWeight: '700',
    color: '#122F45',
  },
  saveBtn: {
    flex: 1,
    height: 50,
    borderRadius: 16,
    backgroundColor: '#122F45',
    alignItems: 'center',
    justifyContent: 'center',
  },
  saveBtnDisabled: {
    opacity: 0.6,
  },
  saveLabel: {
    fontSize: 15,
    fontWeight: '700',
    color: '#FFFFFF',
  },
});

export default BodyProfileScreen;
