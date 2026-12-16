/**
 * BodyProfileScreen — let the user create / edit their calibrated body.
 *
 * Month 1 of docs/AIWARDROBE_6_MONTH_BODY_FIT_VTON_PLAN.md. This screen
 * captures the data that the fit engine and (future) SAM 3D Body photo
 * analysis both consume. The MVP flow is manual entry; the photo upload
 * for SAM lands in Month 3.
 *
 * Sections:
 *   1. Height (with source choice: Apple Measure vs manual)
 *   2. Weight (optional)
 *   3. Body Type (chips, from shared src/types/bodyTypes.ts BODY_TYPES)
 *   4. Gender (4 options)
 *   5. Optional measurements (chest, waist, hips, shoulders, arm, inseam, foot)
 *   6. Privacy toggles (retain source photo, retain mesh)
 *
 * Persisted via bodyProfileStore (Zustand + AsyncStorage). On save, we
 * also PATCH /body-profiles/:id so the server has a copy.
 *
 * Navigation:
 *   - Reachable from Profile tab (added in Month 1 nav wiring) and
 *     from the try-on screen ("Set up body profile" CTA in Month 2).
 */

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  View,
  Text,
  ScrollView,
  TextInput,
  Pressable,
  Switch,
  StyleSheet,
  Alert,
  ActivityIndicator,
} from 'react-native';
import { useTranslation } from 'react-i18next';
import { useNavigation } from '@react-navigation/native';
import type { NativeStackNavigationProp } from '@react-navigation/native-stack';
import * as ImagePicker from 'expo-image-picker';

import { useBodyProfileStore, selectActiveProfile } from '../store/bodyProfileStore';
import { BODY_TYPES, BodyTypeId } from '../src/types/bodyTypes';
import type { BodyProfile, GenderOption, BodyProfileSource } from '../src/types/bodyProfile';
import type { MannequinSpec } from '../src/types/mannequin';
import type { RootStackParamList } from '../navigation/types';
import useAuthStore from '../store/auth';
import MannequinCanvas from '../src/components/MannequinCanvas';
import { buildOfflineFallbackMannequinSpec, deriveMannequinFromPhoto } from '../src/services/mannequinService';
import { colors as themeColors } from '../src/theme';

const GENDERS: GenderOption[] = ['male', 'female', 'other', 'prefer_not_to_say'];
const HEIGHT_SOURCES: { id: BodyProfileSource; key: string }[] = [
  { id: 'apple_measure', key: 'heightSourceApple' },
  { id: 'manual', key: 'heightSourceManual' },
  { id: 'photo_mannequin_v1', key: 'heightSourcePhoto' },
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

const BodyProfileScreen: React.FC = () => {
  const { t } = useTranslation();
  const nav = useNavigation<NativeStackNavigationProp<RootStackParamList>>();
  const user = useAuthStore((s: ReturnType<typeof useAuthStore.getState>) => s.user);

  const activeProfile = useBodyProfileStore(selectActiveProfile);
  const createProfile = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.createProfile);
  const updateProfile = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.updateProfile);
  const setHeight = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setHeight);
  const setWeight = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setWeight);
  const setBodyType = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setBodyType);
  const setGender = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setGender);
  const setMeasurement = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setMeasurement);
  const setMannequinSpec = useBodyProfileStore((s: ReturnType<typeof useBodyProfileStore.getState>) => s.setMannequinSpec);

  const [heightCm, setHeightCmLocal] = useState('175');
  const [weight, setWeightLocal] = useState('70');
  const [bodyType, setBodyTypeLocal] = useState<BodyTypeId>('average');
  const [gender, setGenderLocal] = useState<GenderOption>('male');
  const [heightSource, setHeightSourceLocal] = useState<BodyProfileSource>('manual');
  const [derivedSpec, setDerivedSpec] = useState<MannequinSpec | null>(null);
  const [derivingPhoto, setDerivingPhoto] = useState(false);
  const [measurements, setMeasurements] = useState<Record<MeasurementKey, string>>({
    shoulderWidth: '',
    chest: '',
    waist: '',
    hips: '',
    armLength: '',
    inseam: '',
    footLength: '',
  });
  const [retainPhoto, setRetainPhoto] = useState(false);
  const [retainMesh, setRetainMesh] = useState(true);
  const [saving, setSaving] = useState(false);

  // Hydrate local state from active profile
  useEffect(() => {
    if (!activeProfile) return;
    setHeightCmLocal(String(activeProfile.height.valueCm));
    setWeightLocal(activeProfile.weightKg != null ? String(activeProfile.weightKg) : '70');
    setBodyTypeLocal((activeProfile.bodyType ?? 'average') as BodyTypeId);
    setGenderLocal((activeProfile.gender ?? 'male') as GenderOption);
    setHeightSourceLocal(activeProfile.height.source);
    setDerivedSpec(activeProfile.mannequinSpec ?? null);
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
    setRetainPhoto(activeProfile.privacy?.retainSourcePhoto ?? false);
    setRetainMesh(activeProfile.privacy?.retainMesh ?? true);
  }, [activeProfile?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const previewSpec = useMemo<MannequinSpec>(() => {
    if (derivedSpec) return derivedSpec;
    return buildOfflineFallbackMannequinSpec({
      heightCm: parseFloat(heightCm) || 175,
      weightKg: parseFloat(weight) || 70,
      bodyType,
      gender,
    });
  }, [derivedSpec, heightCm, weight, bodyType, gender]);

  const onAutoDeriveFromPhoto = useCallback(async () => {
    try {
      const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
      if (perm.status !== 'granted') {
        Alert.alert(
          t('profile.permissionNeeded', { defaultValue: 'Permission Needed' }),
          t('profile.allowPhotoLibrary', { defaultValue: 'Allow photo library access to select a photo.' }),
        );
        return;
      }
      const picked = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        quality: 0.9,
      });
      if (picked.canceled || !picked.assets?.[0]?.uri) return;

      setDerivingPhoto(true);
      const res = await deriveMannequinFromPhoto(
        {
          photoUri: picked.assets[0].uri,
          heightCm: parseFloat(heightCm) || undefined,
          weightKg: parseFloat(weight) || undefined,
          bodyType,
          gender,
          useVlmRefinement: true,
        },
        { allowOfflineFallback: true, fallbackToEdgeProxy: true },
      );

      const spec = res.mannequinSpec;
      setDerivedSpec(spec);
      const est = spec.estimatedMeasurementsCm;
      if (est?.heightCm) setHeightCmLocal(String(Math.round(est.heightCm)));
      if (spec.bodyType) setBodyTypeLocal(spec.bodyType as BodyTypeId);
      if (spec.genderPresentation === 'male' || spec.genderPresentation === 'female') {
        setGenderLocal(spec.genderPresentation);
      }
      if (spec.derivationMethod !== 'fallback_default') {
        setHeightSourceLocal('photo_mannequin_v1');
      }
      setMeasurements((prev) => ({
        ...prev,
        shoulderWidth: est?.shoulderWidthCm ? String(est.shoulderWidthCm) : prev.shoulderWidth,
        chest: est?.chestCm ? String(est.chestCm) : prev.chest,
        waist: est?.waistCm ? String(est.waistCm) : prev.waist,
        hips: est?.hipsCm ? String(est.hipsCm) : prev.hips,
        armLength: est?.armLengthCm ? String(est.armLengthCm) : prev.armLength,
        inseam: est?.inseamCm ? String(est.inseamCm) : prev.inseam,
      }));

      let profileId = activeProfile?.id;
      if (!profileId && user?.id) {
        profileId = createProfile(user.id).id;
      }
      if (profileId) {
        setMannequinSpec(profileId, spec);
      }
    } catch (err: any) {
      Alert.alert(t('common.error'), err?.message ?? 'Photo derivation failed');
    } finally {
      setDerivingPhoto(false);
    }
  }, [activeProfile?.id, bodyType, createProfile, gender, heightCm, setMannequinSpec, t, user?.id, weight]);

  const onSave = useCallback(async () => {
    if (!user?.id) {
      Alert.alert(t('common.error'), 'Not signed in');
      return;
    }
    const h = parseFloat(heightCm);
    const w = parseFloat(weight);
    if (Number.isNaN(h) || h < 80 || h > 250) {
      Alert.alert(t('common.error'), 'Height must be between 80 and 250 cm');
      return;
    }
    if (Number.isNaN(w) || w < 20 || w > 300) {
      Alert.alert(t('common.error'), 'Weight must be between 20 and 300 kg');
      return;
    }

    setSaving(true);
    try {
      let profile: BodyProfile | undefined = activeProfile;
      if (!profile) {
        profile = createProfile(user.id);
      }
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
        privacy: { retainSourcePhoto: retainPhoto, retainMesh },
        ...(derivedSpec ? { mannequinSpec: derivedSpec } : {}),
      });

      const updatedProfile = useBodyProfileStore.getState().profiles[profile.id];
      const syncedMeasurements = updatedProfile?.measurements ?? {};
      const syncedSpec = derivedSpec ?? updatedProfile?.mannequinSpec;

      // Mirror to the server (best-effort, don't block the user).
      // Served by the `body-profiles` Edge Function (replaces Express
      // POST /body-profiles); session JWT is attached automatically.
      try {
        const { supabase } = require('../lib/supabase') as typeof import('../lib/supabase');
        await supabase.functions.invoke('body-profiles', {
          body: {
            action: 'create',
            profile: {
              height: { valueCm: h, source: heightSource },
              weightKg: w,
              bodyType,
              gender,
              measurements: syncedMeasurements,
              ...(syncedSpec ? { mannequinSpec: syncedSpec } : {}),
              privacy: { retainSourcePhoto: retainPhoto, retainMesh },
            },
          },
        });
      } catch (serverErr) {
        // Local save already succeeded; don't fail the user on a network blip.
        console.warn('[BodyProfile] server sync failed:', serverErr);
      }

      Alert.alert(t('bodyProfile.saved'));
      nav.goBack();
    } catch (err: any) {
      Alert.alert(t('common.error'), err?.message ?? 'Save failed');
    } finally {
      setSaving(false);
    }
  }, [
    user, activeProfile, heightCm, weight, heightSource, bodyType, gender,
    measurements, retainPhoto, retainMesh, derivedSpec, t, nav,
    createProfile, setHeight, setWeight, setBodyType, setGender, setMeasurement, updateProfile,
  ]);

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      <Text style={styles.title}>{t('bodyProfile.title')}</Text>
      <Text style={styles.subtitle}>{t('bodyProfile.subtitle')}</Text>

      {/* ── Live Mannequin Preview + Auto-Derive from Photo ───────────── */}
      <View style={styles.mannequinCard}>
        <MannequinCanvas
          testID="bodyProfileMannequinCanvas"
          mannequinSpec={previewSpec}
          width={210}
          height={280}
          emptyLabel=""
        />
        <View style={styles.mannequinMeta}>
          <Text style={styles.mannequinMetaText}>
            {previewSpec.bodyType} · {previewSpec.confidence.overall} ({Math.round(previewSpec.confidence.score * 100)}%)
          </Text>
          {previewSpec.unknowns.length > 0 ? (
            <Text style={styles.hint}>{previewSpec.unknowns.join(' · ')}</Text>
          ) : null}
        </View>
        <View style={styles.mannequinActions}>
          <Pressable
            testID="bodyProfileDerivePhotoBtn"
            style={[styles.deriveBtn, derivingPhoto && styles.saveBtnDisabled]}
            onPress={() => void onAutoDeriveFromPhoto()}
            disabled={derivingPhoto}
            accessibilityRole="button"
          >
            {derivingPhoto ? (
              <ActivityIndicator color="#fff" size="small" />
            ) : (
              <Text style={styles.deriveBtnLabel}>
                {t('bodyProfile.autoDerivePhoto', { defaultValue: 'Auto-Derive from Photo' })}
              </Text>
            )}
          </Pressable>
          <Pressable
            testID="bodyProfileTryOnBtn"
            style={styles.tryOnBtn}
            onPress={() => nav.navigate('MannequinTryOn', { sourceScreen: 'BodyProfile' })}
            accessibilityRole="button"
          >
            <Text style={styles.tryOnBtnLabel}>
              {t('profile.tryOnMannequin', { defaultValue: 'Try on mannequin' })}
            </Text>
          </Pressable>
        </View>
      </View>

      {/* ── Height ────────────────────────────────────────────────────── */}
      <Text style={styles.sectionLabel}>{t('bodyProfile.height')}</Text>
      <TextInput
        style={styles.input}
        value={heightCm}
        keyboardType="numeric"
        onChangeText={setHeightCmLocal}
        placeholder="175"
        placeholderTextColor={'#9CA3AF'}
      />
      <Text style={styles.hint}>{t('bodyProfile.heightHint')}</Text>

      <Text style={[styles.sectionLabel, styles.spacedLabel]}>
        {t('bodyProfile.heightSource')}
      </Text>
      <View style={styles.chipRow}>
        {HEIGHT_SOURCES.map((src) => {
          const isActive = heightSource === src.id;
          return (
            <Pressable
              key={src.id}
              accessibilityRole="button"
              accessibilityState={{ selected: isActive }}
              onPress={() => setHeightSourceLocal(src.id)}
              style={[styles.chip, isActive && styles.chipActive]}
            >
              <Text style={[styles.chipLabel, isActive && styles.chipLabelActive]}>
                {t(`bodyProfile.${src.key}`)}
              </Text>
            </Pressable>
          );
        })}
      </View>

      {/* ── Weight ────────────────────────────────────────────────────── */}
      <Text style={[styles.sectionLabel, styles.spacedLabel]}>{t('bodyProfile.weight')}</Text>
      <TextInput
        style={styles.input}
        value={weight}
        keyboardType="numeric"
        onChangeText={setWeightLocal}
        placeholder="70"
        placeholderTextColor={'#9CA3AF'}
      />
      <Text style={styles.hint}>{t('bodyProfile.weightHint')}</Text>

      {/* ── Body type ─────────────────────────────────────────────────── */}
      <Text style={[styles.sectionLabel, styles.spacedLabel]}>{t('bodyProfile.bodyType')}</Text>
      <View style={styles.bodyTypeGrid}>
        {BODY_TYPES.map((bt) => {
          const isActive = bodyType === bt.id;
          return (
            <Pressable
              key={bt.id}
              onPress={() => setBodyTypeLocal(bt.id as BodyTypeId)}
              accessibilityRole="button"
              accessibilityState={{ selected: isActive }}
              style={[styles.btChip, isActive && styles.btChipActive]}
            >
              <Text style={[styles.btLabel, isActive && styles.btLabelActive]}>{bt.label}</Text>
              <Text style={[styles.btDesc, isActive && styles.btDescActive]}>{bt.desc}</Text>
            </Pressable>
          );
        })}
      </View>

      {/* ── Gender ────────────────────────────────────────────────────── */}
      <Text style={[styles.sectionLabel, styles.spacedLabel]}>{t('bodyProfile.gender')}</Text>
      <View style={styles.chipRow}>
        {GENDERS.map((g) => {
          const labelKey =
            g === 'male' ? 'genderMale'
            : g === 'female' ? 'genderFemale'
            : g === 'other' ? 'genderOther'
            : 'genderPreferNot';
          const isActive = gender === g;
          return (
            <Pressable
              key={g}
              onPress={() => setGenderLocal(g)}
              accessibilityRole="button"
              accessibilityState={{ selected: isActive }}
              style={[styles.chip, isActive && styles.chipActive]}
            >
              <Text style={[styles.chipLabel, isActive && styles.chipLabelActive]}>
                {t(`bodyProfile.${labelKey}`)}
              </Text>
            </Pressable>
          );
        })}
      </View>

      {/* ── Measurements (optional) ───────────────────────────────────── */}
      <Text style={[styles.sectionLabel, styles.spacedLabel]}>
        {t('bodyProfile.measurements')}
      </Text>
      <Text style={styles.hint}>{t('bodyProfile.measurementsHint')}</Text>
      <View style={styles.measurementGrid}>
        {MEASUREMENT_FIELDS.map((field) => (
          <View key={field.key} style={styles.measurementCell}>
            <Text style={styles.measurementLabel}>
              {t(`bodyProfile.${field.labelKey}`)} (cm)
            </Text>
            <TextInput
              style={styles.input}
              value={measurements[field.key]}
              keyboardType="numeric"
              onChangeText={(v) =>
                setMeasurements((prev) => ({ ...prev, [field.key]: v }))
              }
              placeholder="—"
              placeholderTextColor={'#9CA3AF'}
            />
          </View>
        ))}
      </View>

      {/* ── Privacy ───────────────────────────────────────────────────── */}
      <Text style={[styles.sectionLabel, styles.spacedLabel]}>
        {t('bodyProfile.privacyTitle')}
      </Text>
      <View style={styles.privacyRow}>
        <View style={{ flex: 1, paddingRight: 12 }}>
          <Text style={styles.privacyLabel}>{t('bodyProfile.privacyRetainPhoto')}</Text>
          <Text style={styles.hint}>{t('bodyProfile.privacyRetainPhotoHint')}</Text>
        </View>
        <Switch
          value={retainPhoto}
          onValueChange={setRetainPhoto}
          accessibilityLabel={t('bodyProfile.privacyRetainPhoto')}
        />
      </View>
      <View style={styles.privacyRow}>
        <View style={{ flex: 1, paddingRight: 12 }}>
          <Text style={styles.privacyLabel}>{t('bodyProfile.privacyRetainMesh')}</Text>
        </View>
        <Switch
          value={retainMesh}
          onValueChange={setRetainMesh}
          accessibilityLabel={t('bodyProfile.privacyRetainMesh')}
        />
      </View>

      {/* ── Save ──────────────────────────────────────────────────────── */}
      <Pressable
        style={[styles.saveBtn, saving && styles.saveBtnDisabled]}
        onPress={onSave}
        disabled={saving}
        accessibilityRole="button"
      >
        {saving
          ? <ActivityIndicator color="#fff" />
          : <Text style={styles.saveLabel}>{t('bodyProfile.save')}</Text>}
      </Pressable>
    </ScrollView>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#fff' },
  content: { padding: 20, paddingBottom: 60 },
  title: { fontSize: 26, fontWeight: '700', marginBottom: 6 },
  subtitle: { fontSize: 14, color: '#666', marginBottom: 22 },
  sectionLabel: { fontSize: 15, fontWeight: '600', marginBottom: 6 },
  spacedLabel: { marginTop: 18 },
  input: {
    borderWidth: 1,
    borderColor: '#E0E0E0',
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 16,
    backgroundColor: '#F8F8F8',
  },
  hint: { fontSize: 12, color: '#888', marginTop: 4 },
  chipRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  chip: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 20,
    backgroundColor: '#F0F0F0',
    borderWidth: 1,
    borderColor: 'transparent',
  },
  chipActive: { backgroundColor: '#0055FF', borderColor: '#0055FF' },
  chipLabel: { color: '#333', fontSize: 14, fontWeight: '500' },
  chipLabelActive: { color: '#fff' },
  bodyTypeGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  btChip: {
    flexBasis: '48%',
    padding: 12,
    borderRadius: 12,
    backgroundColor: '#F0F0F0',
    borderWidth: 1,
    borderColor: 'transparent',
  },
  btChipActive: { backgroundColor: '#E0EBFF', borderColor: '#0055FF' },
  btLabel: { fontSize: 15, fontWeight: '600', color: '#222' },
  btLabelActive: { color: '#0055FF' },
  btDesc: { fontSize: 12, color: '#666', marginTop: 2 },
  btDescActive: { color: '#0055FF' },
  measurementGrid: { marginTop: 8, gap: 10 },
  measurementCell: {},
  measurementLabel: { fontSize: 13, color: '#444', marginBottom: 4 },
  privacyRow: { flexDirection: 'row', alignItems: 'center', paddingVertical: 10 },
  privacyLabel: { fontSize: 14, fontWeight: '500' },
  saveBtn: {
    backgroundColor: '#0055FF',
    paddingVertical: 14,
    borderRadius: 12,
    alignItems: 'center',
    marginTop: 28,
  },
  mannequinCard: {
    alignItems: 'center',
    backgroundColor: '#F5F7FC',
    borderRadius: 16,
    padding: 16,
    marginBottom: 20,
    gap: 10,
  },
  mannequinMeta: { alignItems: 'center' },
  mannequinMetaText: { fontSize: 13, fontWeight: '600', color: '#0A1931', textTransform: 'capitalize' },
  mannequinActions: { flexDirection: 'row', gap: 10, width: '100%' },
  deriveBtn: {
    flex: 1,
    backgroundColor: '#0A1931',
    paddingVertical: 12,
    paddingHorizontal: 12,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
  },
  deriveBtnLabel: { color: '#fff', fontSize: 13, fontWeight: '600' },
  tryOnBtn: {
    paddingVertical: 12,
    paddingHorizontal: 14,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#0055FF',
    backgroundColor: '#fff',
    alignItems: 'center',
    justifyContent: 'center',
  },
  tryOnBtnLabel: { color: '#0055FF', fontSize: 13, fontWeight: '600' },
  saveBtnDisabled: { opacity: 0.6 },
  saveLabel: { color: '#fff', fontSize: 16, fontWeight: '600' },
});

export default BodyProfileScreen;
