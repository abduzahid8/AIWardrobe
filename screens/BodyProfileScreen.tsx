/**
 * Personal measurements are independent of visual mannequin settings.
 * Photo analysis is opt-in and cannot enable source-photo retention.
 * Cloud writes are restricted to the signed-in user's active profile.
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
import { consentToPhotoAnalysis, deriveMannequinFromPhoto } from '../src/services/mannequinService';
import { manualSpec, validSpec } from '../src/services/mannequinFit';
import { syncProfile, restoreMannequin } from '../src/services/mannequinProfile';
import { SafeAreaView } from 'react-native-safe-area-context';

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

  const [heightCm, setHeightCmLocal] = useState('');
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
  const [retainMesh, setRetainMesh] = useState(true);
  const [saving, setSaving] = useState(false);

  // Hydrate local state from active profile
  useEffect(() => {
    if (!activeProfile) return;
    setHeightCmLocal(activeProfile.heightConfirmed === false ? '' : String(activeProfile.height.valueCm));
    setWeightLocal(activeProfile.weightKg != null ? String(activeProfile.weightKg) : '70');
    setBodyTypeLocal((activeProfile.bodyType ?? 'average') as BodyTypeId);
    setGenderLocal((activeProfile.gender ?? 'male') as GenderOption);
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
  }, [user?.id,activeProfile]);

  // Keep the preview in sync on same-profile edits without resetting unsaved form values.
  useEffect(() => {
    const next = activeProfile?.mannequinSpec;
    setDerivedSpec(validSpec(next) ? next : null);
  }, [activeProfile?.id, activeProfile?.mannequinSpec]);

  const previewSpec = useMemo(() => derivedSpec ?? manualSpec('male',bodyType,parseFloat(heightCm)),
    [derivedSpec,heightCm,bodyType]);
  const onAutoDeriveFromPhoto = useCallback(async () => {
    try {
      const genderModel = await consentToPhotoAnalysis();
      if (!genderModel) return;
      const picked = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        quality: 0.9,
      });
      if (picked.canceled || !picked.assets?.[0]?.uri) return;

      setDerivingPhoto(true);
      const {bodySpec:spec} = await deriveMannequinFromPhoto({
        photoUri:picked.assets[0].uri, genderModel, photoProcessingConsent:true,
        heightCm:activeProfile?.heightConfirmed ? parseFloat(heightCm) || undefined : undefined,
      });
      if (useAuthStore.getState().user?.id !== user?.id) return;
      setDerivedSpec(spec);
      let profileId = activeProfile?.id;
      if (!profileId && user?.id) {
        profileId = createProfile(user.id).id;
      }
      if (profileId) {
        setMannequinSpec(profileId, spec);
        void syncProfile(profileId);
      }
    } catch (err) {
      Alert.alert(t('common.error'), err instanceof Error ? err.message : 'Photo derivation failed');
    } finally {
      setDerivingPhoto(false);
    }
  }, [activeProfile?.id, activeProfile?.heightConfirmed, createProfile, heightCm, setMannequinSpec, t, user?.id]);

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
        ...(derivedSpec ? { mannequinSpec: derivedSpec } : {}),
      });

      const synced = await syncProfile(profile.id,true);
      Alert.alert(synced === 'synced' ? t('bodyProfile.saved') : 'Saved on this device. Cloud sync failed.');
      nav.goBack();
    } catch (err) {
      Alert.alert(t('common.error'), err instanceof Error ? err.message : 'Save failed');
    } finally {
      setSaving(false);
    }
  }, [
    user, activeProfile, heightCm, weight, heightSource, bodyType, gender,
    measurements, retainMesh, derivedSpec, t, nav,
    createProfile, setHeight, setWeight, setBodyType, setGender, setMeasurement, updateProfile,
  ]);

  return (
    <SafeAreaView style={styles.container}>
    <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.content}>
      <Pressable testID="bodyProfileBack" accessibilityRole="button" onPress={()=>nav.goBack()} hitSlop={10}>
        <Text style={styles.back}>{t('common.back')}</Text>
      </Pressable>
      <Text style={styles.title}>{t('bodyProfile.title')}</Text>
      <Text style={styles.subtitle}>{t('bodyProfile.subtitle')}</Text>

      {/* ── Live Mannequin Preview + Auto-Derive from Photo ───────────── */}
      <View style={styles.mannequinCard}>
        <MannequinCanvas
          testID="bodyProfileMannequinCanvas"
          mannequinSpec={previewSpec}
          width={210}
          height={280}
        />
        <View style={styles.mannequinMeta}>
          <Text style={styles.mannequinMetaText}>
            {derivingPhoto ? 'Analyzing 3D proportions…' : previewSpec.source === 'manual' ?
              'Studio preview' : 'Photo estimate · ' + Math.round(previewSpec.confidence.overall * 100) + '% confidence'}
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
        testID="bodyProfileHeight"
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
      <Text style={styles.hint}>Your source photo is discarded after analysis.</Text>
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
        testID="bodyProfileSave"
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
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#fff' },
  content: { padding: 20, paddingBottom: 60 },
  back: {fontWeight: '600', color: '#173A55', fontSize:16, marginBottom:12},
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
