/**
 * MannequinTryOnScreen — Photo-Derived Parametric Mannequin & Multi-Item Full-Outfit Try-On (R1, R2, R3)
 *
 * Features:
 *   1. Zero-manual-entry photo-to-mannequin derivation via `deriveMannequinFromPhoto`
 *      (`expo-image-picker` gallery/camera -> `MannequinSpec` -> persisted to `bodyProfileStore`).
 *   2. Honest derivation diagnostics: `derivationMethod`, confidence level/score, estimated
 *      anthropometric measurements, and explicit `unknowns` warnings (e.g., cropped legs, offline fallback).
 *   3. Multi-slot outfit composition (`top`, `layer`, `bottom`, `shoes`, `dress`, `accessory`)
 *      from route `initialItems`/`initialGarments`, user wardrobe, shop catalog, or bundled samples,
 *      with tuck policy (`tucked` / `untucked`) and `fitIntent` (`slim` / `regular` / `relaxed` / `oversized`).
 *   4. Instant 60fps `MannequinCanvas` preview + on-demand HD server composite (`renderMultiGarmentOutfit`)
 *      gated by `useSubscriptionGate().requireFeature('tryOns')`.
 *   5. `fitEngine` (`assessFit`) size/zone guidance + `syntheticFitDisclaimer` + privacy (`retainSourcePhoto: false`).
 *
 * Media Boundary Compliance:
 *   - Imports `Image` exclusively from `../src/components/MediaImage`.
 */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  ScrollView,
  StyleSheet,
  TouchableOpacity,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { useRoute, type RouteProp } from '@react-navigation/native';
import * as ImagePicker from 'expo-image-picker';
import * as Haptics from 'expo-haptics';
import { LinearGradient } from 'expo-linear-gradient';
import { useTranslation } from 'react-i18next';

import { ScaledText } from '../components/ui/ScaledText';
import { Image as MediaImage } from '../src/components/MediaImage';
import MannequinCanvas, { type MannequinCanvasGarment } from '../src/components/MannequinCanvas';
import { useAppNavigation } from '../hooks/useAppNavigation';
import type { MannequinTryOnInputItem, RootStackParamList } from '../navigation/types';
import {
  buildOfflineFallbackMannequinSpec,
  deriveMannequinFromPhoto,
  mapCategoryToTryOnSlot,
  normalizeGarmentForTryOn,
  renderMultiGarmentOutfit,
} from '../src/services/mannequinService';
import { syntheticFitDisclaimer, createTryOnRequest, tryOnUnavailable } from '../src/services/vision/outfitBoard';
import { assessFit } from '../src/lib/fit/fitEngine';
import {
  SEED_GARMENT_PHYSICAL_PROFILES,
  type GarmentCategory,
  type GarmentPhysicalProfile,
} from '../src/types/garment';
import type {
  GarmentFitIntent,
  GarmentTryOnInput,
  MannequinSpec,
  MultiGarmentTryOnResult,
  TryOnGarmentSlot,
} from '../src/types/mannequin';
import type { BodyProfile } from '../src/types/bodyProfile';
import useAuthStore from '../store/auth';
import useBodyProfileStore, {
  selectActiveMannequinSpec,
  selectActiveProfile,
} from '../store/bodyProfileStore';
import useWardrobeStore from '../store/wardrobeStore';
import useShopCatalogStore from '../store/shopCatalogStore';
import { useSubscriptionGate } from '../src/hooks/useSubscriptionGate';

const SLOTS: TryOnGarmentSlot[] = ['top', 'layer', 'bottom', 'shoes', 'dress', 'accessory'];
const FIT_INTENTS: GarmentFitIntent[] = ['slim', 'regular', 'relaxed', 'oversized'];

interface SampleGarmentOption extends MannequinCanvasGarment {
  sourceLabel: 'sample' | 'wardrobe' | 'shop' | 'look';
}

const BUNDLED_SAMPLE_GARMENTS: SampleGarmentOption[] = [
  {
    id: 'sample_white_tshirt',
    name: 'White Crew T-Shirt',
    slot: 'top',
    category: 'top',
    subCategory: 't-shirt',
    imageUri: require('../assets/images/basic_white_tshirt.png'),
    fitIntent: 'regular',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_polo_navy',
    name: 'Navy Knit Polo',
    slot: 'top',
    category: 'top',
    subCategory: 'polo',
    imageUri: require('../assets/images/basic_polo_navy.png'),
    fitIntent: 'slim',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_sweater',
    name: 'Crewneck Sweater',
    slot: 'top',
    category: 'top',
    subCategory: 'sweater',
    imageUri: require('../assets/images/basic_sweater.png'),
    fitIntent: 'regular',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_cardigan',
    name: 'Ribbed Cardigan',
    slot: 'layer',
    category: 'outerwear',
    subCategory: 'cardigan',
    imageUri: require('../assets/images/basic_cardigan.png'),
    fitIntent: 'relaxed',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_zip_hoodie',
    name: 'Zip Hoodie Layer',
    slot: 'layer',
    category: 'outerwear',
    subCategory: 'hoodie',
    imageUri: require('../assets/images/basic_zip_hoodie.png'),
    fitIntent: 'relaxed',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_brown_pants',
    name: 'Tailored Brown Trousers',
    slot: 'bottom',
    category: 'bottom',
    subCategory: 'trousers',
    imageUri: require('../assets/images/basic_brown_pants.png'),
    fitIntent: 'regular',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_white_trousers',
    name: 'Ivory Pleated Trousers',
    slot: 'bottom',
    category: 'bottom',
    subCategory: 'trousers',
    imageUri: require('../assets/images/basic_white_trousers.png'),
    fitIntent: 'regular',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_brown_loafers',
    name: 'Brown Leather Loafers',
    slot: 'shoes',
    category: 'shoes',
    subCategory: 'loafers',
    imageUri: require('../assets/images/basic_brown_loafers.png'),
    fitIntent: 'regular',
    sourceLabel: 'sample',
  },
  {
    id: 'sample_grey_loafers',
    name: 'Grey Suede Loafers',
    slot: 'shoes',
    category: 'shoes',
    subCategory: 'loafers',
    imageUri: require('../assets/images/basic_grey_loafers.png'),
    fitIntent: 'regular',
    sourceLabel: 'sample',
  },
];

function resolveInitialItemImage(item: MannequinTryOnInputItem): string | number | undefined {
  const candidates = [item.imageUrl, item.thumbnailUrl, item.image];
  for (const cand of candidates) {
    if (typeof cand === 'number') return cand;
    if (typeof cand === 'string' && cand.trim().length > 0) return cand.trim();
  }
  return undefined;
}

function resolveSlotForInputItem(item: MannequinTryOnInputItem): TryOnGarmentSlot {
  if (item.slot) return item.slot;
  const candidateFields = [
    item.macroCategory,
    item.category,
    item.type,
    item.garmentType,
    item.subCategory,
  ];
  const outerwearHintRe = /\b(jacket|coat|blazer|cardigan|hoodie|trench|parka|overcoat|vest|gilet|outerwear)\b/i;

  for (const rawField of candidateFields) {
    const token = typeof rawField === 'string' ? rawField.trim().toLowerCase() : '';
    if (!token || token === 'other') continue;
    if (/^(shoes?|footwear|sneakers?|loafers?|boots?|heels?|sandals?)$/.test(token)) return 'shoes';
    if (/^(dress|dresses|gown|jumpsuit|romper)$/.test(token)) return 'dress';
    if (/^(outerwear|layer|jacket|coat|blazer|cardigan|hoodie|trench|parka|overcoat|vest|gilet)$/.test(token)) {
      return 'layer';
    }
    if (/^(bottom|bottoms|lower_body|pants|trousers|jeans|chinos|skirt|shorts|leggings)$/.test(token)) {
      return 'bottom';
    }
    if (/^(accessory|accessories|hat|cap|beanie|scarf|belt|bag|handbag|tote|backpack|watch|sunglasses|tie)$/.test(token)) {
      return 'accessory';
    }
    if (/^(top|tops|upper_body|shirt|t-shirt|tee|polo|sweater)$/.test(token)) {
      return outerwearHintRe.test(`${item.subCategory || ''} ${item.name || ''}`) ? 'layer' : 'top';
    }
  }

  const combinedName = `${item.subCategory || ''} ${item.name || ''}`.toLowerCase();
  if (/\boxford\b.*\b(shirt|button|collar|polo)\b/.test(combinedName)) {
    return 'top';
  }
  return mapCategoryToTryOnSlot(
    item.category || item.garmentType || item.type || item.macroCategory,
    item.subCategory || item.macroCategory,
    item.name,
  );
}

function normalizeInitialToSlotMap(
  initialGarments?: GarmentTryOnInput[],
  initialItems?: MannequinTryOnInputItem[],
): Partial<Record<TryOnGarmentSlot, MannequinCanvasGarment>> {
  const map: Partial<Record<TryOnGarmentSlot, MannequinCanvasGarment>> = {};

  if (Array.isArray(initialGarments)) {
    for (const g of initialGarments) {
      if (!g || !g.slot) continue;
      map[g.slot] = {
        id: g.id,
        name: g.name || g.subCategory || g.category || g.slot,
        slot: g.slot,
        imageUri: g.imageUri,
        category: g.category,
        subCategory: g.subCategory,
        fitIntent: g.fitIntent || 'regular',
        tuckPolicy: g.tuckPolicy || 'auto',
      };
    }
  }

  if (Array.isArray(initialItems)) {
    initialItems.forEach((item, idx) => {
      if (!item) return;
      const slot = resolveSlotForInputItem(item);
      if (map[slot]) return;
      const imageUri = resolveInitialItemImage(item);
      map[slot] = {
        id: String(item.id || `initial-${slot}-${idx}`),
        name: item.name || item.subCategory || item.category || slot,
        slot,
        imageUri,
        category: item.category || item.garmentType || item.type,
        subCategory: item.subCategory || item.macroCategory,
        fitIntent: item.fitIntent || 'regular',
        tuckPolicy: item.tuckPolicy || 'auto',
      };
    });
  }

  return map;
}

function formatUnknownLabel(code: string): string {
  return code
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function mapSlotToFitCategory(garment: MannequinCanvasGarment): GarmentCategory {
  const text = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`.toLowerCase();
  if (garment.slot === 'shoes') return 'shoes';
  if (garment.slot === 'dress') return 'dress';
  if (garment.slot === 'layer') return /coat|trench|parka|overcoat/.test(text) ? 'coat' : 'jacket';
  if (garment.slot === 'bottom') {
    if (/skirt/.test(text)) return 'skirt';
    if (/jean|denim/.test(text)) return 'jeans';
    return 'pants';
  }
  return 'top';
}

export default function MannequinTryOnScreen() {
  const { t } = useTranslation();
  const navigation = useAppNavigation();
  const route = useRoute<RouteProp<RootStackParamList, 'MannequinTryOn'>>();
  const params = route.params;

  const user = useAuthStore((s) => s.user);
  const activeProfile = useBodyProfileStore(selectActiveProfile);
  const storedSpec = useBodyProfileStore(selectActiveMannequinSpec);
  const createProfile = useBodyProfileStore((s) => s.createProfile);
  const setMannequinSpec = useBodyProfileStore((s) => s.setMannequinSpec);
  const garmentProfiles = useBodyProfileStore((s) => s.garmentProfiles);

  const wardrobeItems = useWardrobeStore((s) => s.items);
  const shopCatalogItems = useShopCatalogStore((s) => s.items);
  const { requireFeature } = useSubscriptionGate();

  const initialSlotMap = useMemo(
    () => normalizeInitialToSlotMap(params?.initialGarments, params?.initialItems),
    [params?.initialGarments, params?.initialItems],
  );

  const initialLookOptions = useMemo<SampleGarmentOption[]>(() => {
    const out: SampleGarmentOption[] = [];
    for (const slot of SLOTS) {
      const g = initialSlotMap[slot];
      if (g) {
        out.push({ ...g, sourceLabel: 'look' });
      }
    }
    return out;
  }, [initialSlotMap]);

  const [selectedBySlot, setSelectedBySlot] = useState<Partial<Record<TryOnGarmentSlot, MannequinCanvasGarment>>>(
    () => initialSlotMap,
  );
  const [activeSlot, setActiveSlot] = useState<TryOnGarmentSlot>(() => {
    const firstPopulated = SLOTS.find((slot) => Boolean(initialSlotMap[slot]));
    return firstPopulated ?? 'top';
  });
  const [deriving, setDeriving] = useState(false);
  const [deriveNotice, setDeriveNotice] = useState<string | null>(null);
  const [deriveError, setDeriveError] = useState<string | null>(null);
  const [renderingComposite, setRenderingComposite] = useState(false);
  const [compositeResult, setCompositeResult] = useState<MultiGarmentTryOnResult | null>(null);
  const [showComposite, setShowComposite] = useState(true);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [showLandmarks, setShowLandmarks] = useState(false);

  const autoOpenedRef = useRef(false);
  const deriveRequestIdRef = useRef(0);
  const renderRequestIdRef = useRef(0);

  // Re-sync initial garments if navigated with new params
  useEffect(() => {
    if (params?.initialGarments || params?.initialItems) {
      const next = normalizeInitialToSlotMap(params.initialGarments, params.initialItems);
      if (Object.keys(next).length > 0) {
        renderRequestIdRef.current += 1;
        setSelectedBySlot(next);
        setCompositeResult(null);
        const firstPopulated = SLOTS.find((slot) => Boolean(next[slot]));
        if (firstPopulated) {
          setActiveSlot(firstPopulated);
        }
      }
    }
  }, [params?.initialGarments, params?.initialItems]);

  const activeSpec: MannequinSpec = useMemo(
    () => storedSpec ?? buildOfflineFallbackMannequinSpec({ profile: activeProfile ?? null }),
    [storedSpec, activeProfile],
  );

  const activeProfileForFit: BodyProfile = useMemo(() => {
    if (activeProfile) return activeProfile;
    const est = activeSpec.estimatedMeasurementsCm;
    return {
      id: 'preview-profile',
      userId: user?.id || 'local-user',
      status: 'ready',
      isActive: true,
      gender: activeSpec.genderPresentation === 'neutral' ? 'prefer_not_to_say' : activeSpec.genderPresentation,
      height: {
        valueCm: est.heightCm,
        confidence: activeSpec.confidence.overall,
        source: activeSpec.derivationMethod === 'fallback_default' ? 'manual' : 'photo_mannequin_v1',
      },
      bodyType: activeSpec.bodyType,
      measurements: {
        shoulderWidth: { valueCm: est.shoulderWidthCm, confidence: activeSpec.confidence.perZone.shoulders, source: 'photo_mannequin_v1' },
        chest: { valueCm: est.chestCm, confidence: activeSpec.confidence.perZone.torso, source: 'photo_mannequin_v1' },
        waist: { valueCm: est.waistCm, confidence: activeSpec.confidence.perZone.waistHips, source: 'photo_mannequin_v1' },
        hips: { valueCm: est.hipsCm, confidence: activeSpec.confidence.perZone.waistHips, source: 'photo_mannequin_v1' },
        torsoLength: { valueCm: est.torsoLengthCm, confidence: activeSpec.confidence.perZone.torso, source: 'photo_mannequin_v1' },
        armLength: { valueCm: est.armLengthCm, confidence: activeSpec.confidence.perZone.shoulders, source: 'photo_mannequin_v1' },
        inseam: { valueCm: est.inseamCm, confidence: activeSpec.confidence.perZone.legs, source: 'photo_mannequin_v1' },
        thigh: { valueCm: est.thighCm, confidence: activeSpec.confidence.perZone.legs, source: 'photo_mannequin_v1' },
      },
      mannequinSpec: activeSpec,
      privacy: { retainSourcePhoto: false, retainMesh: true },
      version: 1,
      createdAt: activeSpec.derivedAt,
      updatedAt: activeSpec.derivedAt,
    };
  }, [activeProfile, activeSpec, user?.id]);

  const activeGarmentsList = useMemo(
    () => SLOTS.map((slot) => selectedBySlot[slot]).filter((g): g is MannequinCanvasGarment => Boolean(g)),
    [selectedBySlot],
  );

  // Build available choices for the selected slot from look items, wardrobe, shop, and bundled samples
  const slotCatalogChoices = useMemo<SampleGarmentOption[]>(() => {
    const seen = new Set<string>();
    const options: SampleGarmentOption[] = [];

    const pushOption = (opt: SampleGarmentOption) => {
      if (opt.slot !== activeSlot) return;
      if (seen.has(opt.id)) return;
      seen.add(opt.id);
      options.push(opt);
    };

    for (const lookItem of initialLookOptions) {
      pushOption(lookItem);
    }

    for (const item of wardrobeItems) {
      const uri = item.imageUrl || item.thumbnailUrl;
      if (!uri) continue;
      const slot = resolveSlotForInputItem({
        id: String(item.id),
        name: item.name,
        category: item.category,
        subCategory: item.subCategory,
      });
      pushOption({
        id: String(item.id),
        name: item.name || item.subCategory || item.category,
        slot,
        category: item.category,
        subCategory: item.subCategory,
        imageUri: uri,
        fitIntent: 'regular',
        sourceLabel: 'wardrobe',
      });
    }

    for (const item of shopCatalogItems.slice(0, 40)) {
      if (!item.imageUrl) continue;
      const slot = resolveSlotForInputItem({
        id: String(item.id),
        name: item.name,
        category: item.category || item.garmentType,
        subCategory: item.garmentType,
        garmentType: item.garmentType,
      });
      pushOption({
        id: String(item.id),
        name: item.name || item.brand || slot,
        slot,
        category: item.category || item.garmentType,
        subCategory: item.garmentType,
        imageUri: item.imageUrl,
        fitIntent: 'regular',
        sourceLabel: 'shop',
      });
    }

    for (const sample of BUNDLED_SAMPLE_GARMENTS) {
      pushOption(sample);
    }

    return options;
  }, [activeSlot, initialLookOptions, wardrobeItems, shopCatalogItems]);

  const processDerivedPhoto = useCallback(
    async (photoUri: string) => {
      const reqId = ++deriveRequestIdRef.current;
      renderRequestIdRef.current += 1;
      setDeriving(true);
      setDeriveError(null);
      setDeriveNotice(null);
      setCompositeResult(null);

      try {
        const res = await deriveMannequinFromPhoto(
          {
            photoUri,
            heightCm: activeProfile?.height?.valueCm,
            gender: activeProfile?.gender,
            weightKg: activeProfile?.weightKg,
            bodyType: activeProfile?.bodyType,
            useVlmRefinement: true,
          },
          {
            allowOfflineFallback: true,
            fallbackToEdgeProxy: true,
          },
        );

        if (reqId !== deriveRequestIdRef.current) return;

        let profileId = activeProfile?.id;
        if (!profileId) {
          const created = createProfile(user?.id || 'local-user');
          profileId = created.id;
        }
        // Privacy by default: never persist raw sourcePhotoUri unless retainSourcePhoto is explicitly enabled.
        setMannequinSpec(profileId, res.mannequinSpec);

        if (res.offlineFallback || res.mannequinSpec.derivationMethod === 'fallback_default') {
          setDeriveNotice(
            t('mannequinTryOn.offlineFallbackNotice', {
              defaultValue:
                'Backend CV is offline — using a low-confidence proportion estimate from your Body Profile.',
            }),
          );
        } else {
          setDeriveNotice(
            t('mannequinTryOn.deriveSuccessNotice', {
              defaultValue: 'Mannequin derived automatically from photo ({{elapsed}} ms).',
              elapsed: res.elapsedMs,
            }),
          );
        }
        void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
      } catch (err) {
        if (reqId !== deriveRequestIdRef.current) return;
        const msg =
          err instanceof Error
            ? err.message
            : t('mannequinTryOn.deriveFailed', {
                defaultValue: 'Could not derive mannequin from this photo. Try a clearer full-body photo.',
              });
        setDeriveError(msg);
      } finally {
        if (reqId === deriveRequestIdRef.current) {
          setDeriving(false);
        }
      }
    },
    [activeProfile, createProfile, setMannequinSpec, user?.id, t],
  );

  const handlePickPhoto = useCallback(
    async (source: 'library' | 'camera') => {
      try {
        if (source === 'camera') {
          const perm = await ImagePicker.requestCameraPermissionsAsync();
          if (perm.status !== 'granted') {
            Alert.alert(
              t('myCloset.permissionNeeded', { defaultValue: 'Permission Needed' }),
              t('myCloset.cameraPermissionRequired', {
                defaultValue: 'Camera permission is required to take a photo.',
              }),
            );
            return;
          }
          const result = await ImagePicker.launchCameraAsync({
            mediaTypes: ['images'],
            quality: 0.9,
          });
          if (!result.canceled && result.assets?.[0]?.uri) {
            await processDerivedPhoto(result.assets[0].uri);
          }
        } else {
          const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
          if (perm.status !== 'granted') {
            Alert.alert(
              t('profile.permissionNeeded', { defaultValue: 'Permission Needed' }),
              t('profile.allowPhotoLibrary', {
                defaultValue: 'Allow photo library access to select a photo.',
              }),
            );
            return;
          }
          const result = await ImagePicker.launchImageLibraryAsync({
            mediaTypes: ['images'],
            quality: 0.9,
          });
          if (!result.canceled && result.assets?.[0]?.uri) {
            await processDerivedPhoto(result.assets[0].uri);
          }
        }
      } catch (err) {
        setDeriveError(err instanceof Error ? err.message : 'Unable to open photo picker.');
      }
    },
    [processDerivedPhoto, t],
  );

  useEffect(() => {
    if (params?.autoOpenPhotoPicker && !autoOpenedRef.current) {
      autoOpenedRef.current = true;
      void handlePickPhoto('library');
    }
  }, [params?.autoOpenPhotoPicker, handlePickPhoto]);

  const handleSelectGarment = useCallback((option: SampleGarmentOption) => {
    void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    renderRequestIdRef.current += 1;
    setCompositeResult(null);
    setRenderError(null);
    setSelectedBySlot((prev) => {
      // Tapping an already-selected garment toggles it off cleanly
      if (prev[option.slot]?.id === option.id) {
        const next = { ...prev };
        delete next[option.slot];
        return next;
      }
      const next = { ...prev, [option.slot]: option };
      if (option.slot === 'dress') {
        delete next.top;
        delete next.bottom;
      } else if (option.slot === 'top' || option.slot === 'bottom') {
        delete next.dress;
      }
      return next;
    });
  }, []);

  const handleClearSlot = useCallback((slot: TryOnGarmentSlot) => {
    void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    renderRequestIdRef.current += 1;
    setCompositeResult(null);
    setRenderError(null);
    setSelectedBySlot((prev) => {
      const next = { ...prev };
      delete next[slot];
      return next;
    });
  }, []);

  const handleClearAllSlots = useCallback(() => {
    void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    renderRequestIdRef.current += 1;
    setCompositeResult(null);
    setRenderError(null);
    setSelectedBySlot({});
  }, []);

  const handleSaveAndReturn = useCallback(() => {
    let profileId = activeProfile?.id;
    if (!profileId) {
      profileId = createProfile(user?.id || 'local-user').id;
    }
    if (!storedSpec || storedSpec.id !== activeSpec.id) {
      setMannequinSpec(profileId, activeSpec);
    }
    void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
    if (navigation.canGoBack()) {
      navigation.goBack();
    } else {
      navigation.navigate('BodyProfile');
    }
  }, [activeProfile?.id, activeSpec, createProfile, navigation, setMannequinSpec, storedSpec, user?.id]);

  const handleToggleTuck = useCallback(() => {
    renderRequestIdRef.current += 1;
    setCompositeResult(null);
    setSelectedBySlot((prev) => {
      const currentTop = prev.top;
      if (!currentTop) return prev;
      const nextPolicy = currentTop.tuckPolicy === 'tucked' ? 'untucked' : 'tucked';
      return {
        ...prev,
        top: { ...currentTop, tuckPolicy: nextPolicy },
      };
    });
  }, []);

  const handleCycleFitIntent = useCallback((slot: TryOnGarmentSlot) => {
    renderRequestIdRef.current += 1;
    setCompositeResult(null);
    setSelectedBySlot((prev) => {
      const cur = prev[slot];
      if (!cur) return prev;
      const idx = FIT_INTENTS.indexOf(cur.fitIntent || 'regular');
      const nextFit = FIT_INTENTS[(idx + 1) % FIT_INTENTS.length];
      return {
        ...prev,
        [slot]: { ...cur, fitIntent: nextFit },
      };
    });
  }, []);

  const handleRenderComposite = useCallback(async () => {
    if (activeGarmentsList.length === 0) {
      setRenderError(
        t('mannequinTryOn.selectAtLeastOne', {
          defaultValue: 'Select at least one garment to render on the mannequin.',
        }),
      );
      return;
    }

    if (!requireFeature('tryOns')) {
      return;
    }

    const reqId = ++renderRequestIdRef.current;
    setRenderingComposite(true);
    setRenderError(null);

    try {
      const preparedGarments: GarmentTryOnInput[] = [];
      for (const g of activeGarmentsList) {
        let uri: string | undefined;
        if (typeof g.imageUri === 'string' && g.imageUri.trim().length > 0) {
          uri = g.imageUri.trim();
        } else if (typeof g.imageUri === 'number') {
          // Resolve bundled transparent PNG asset while preserving RGBA alpha channel
          try {
            const { Asset } = require('expo-asset') as typeof import('expo-asset');
            const asset = Asset.fromModule(g.imageUri);
            await asset.downloadAsync();
            const localUri = asset.localUri || asset.uri;
            if (localUri) {
              const normalized = await normalizeGarmentForTryOn(localUri);
              uri = normalized.dataUri;
            }
          } catch {
            uri = undefined;
          }
        }

        if (uri) {
          preparedGarments.push({
            id: g.id,
            name: g.name,
            slot: g.slot,
            imageUri: uri,
            category: g.category,
            subCategory: g.subCategory,
            fitIntent: g.fitIntent || 'regular',
            tuckPolicy: g.tuckPolicy || 'auto',
          });
        }
      }

      if (reqId !== renderRequestIdRef.current) return;

      if (preparedGarments.length === 0) {
        setRenderError(
          t('mannequinTryOn.noRemoteGarments', {
            defaultValue:
              'Selected sample items only support live 60fps preview here. Choose wardrobe or catalog items for HD server rendering.',
          }),
        );
        return;
      }

      const result = await renderMultiGarmentOutfit({
        mannequinSpec: activeSpec,
        garments: preparedGarments,
        outputWidth: 768,
        outputHeight: 1024,
        includePlacements: true,
      });

      if (reqId !== renderRequestIdRef.current) return;

      setCompositeResult(result);
      setShowComposite(true);
      void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
    } catch (err) {
      if (reqId !== renderRequestIdRef.current) return;
      setRenderError(
        err instanceof Error
          ? err.message
          : t('mannequinTryOn.renderFailed', {
              defaultValue: 'HD composite render is temporarily unavailable; live mannequin preview remains active.',
            }),
      );
    } finally {
      if (reqId === renderRequestIdRef.current) {
        setRenderingComposite(false);
      }
    }
  }, [activeGarmentsList, activeSpec, requireFeature, t]);

  // Honest Fit Engine readout for currently selected garments
  const fitAssessments = useMemo(() => {
    return activeGarmentsList.map((g) => {
      const storedProfile = Object.values(garmentProfiles).find((p) => p.garmentId === g.id);
      const seedMatch =
        storedProfile ??
        SEED_GARMENT_PHYSICAL_PROFILES.find((p) => p.category === mapSlotToFitCategory(g));

      if (!seedMatch) {
        const stubProfile: GarmentPhysicalProfile = {
          id: `unknown_${g.id}`,
          garmentId: g.id,
          sizeLabel: 'Unknown',
          category: mapSlotToFitCategory(g),
          fitIntent: g.fitIntent || 'regular',
          measurements: {},
          source: 'unknown',
        };
        return {
          garment: g,
          assessment: assessFit(activeProfileForFit, stubProfile),
          isSeedProxy: false,
        };
      }

      return {
        garment: g,
        assessment: assessFit(activeProfileForFit, {
          ...seedMatch,
          fitIntent: g.fitIntent || seedMatch.fitIntent,
        }),
        isSeedProxy: !storedProfile,
      };
    });
  }, [activeGarmentsList, garmentProfiles, activeProfileForFit]);

  const disclaimerText = useMemo(() => {
    const req = createTryOnRequest({
      personAssetId: activeSpec.id,
      garmentVariantId: activeGarmentsList[0]?.id || 'none',
      garmentImageAssetId: 'mannequin-preview',
      category: activeGarmentsList[0]?.category || 'top',
      provider: 'mannequin-v1',
    });
    return syntheticFitDisclaimer(tryOnUnavailable(req, 'visualization'));
  }, [activeSpec.id, activeGarmentsList]);

  const activeTop = selectedBySlot.top;
  const activeSlotGarment = selectedBySlot[activeSlot];
  const retainSourcePhoto = activeProfile?.privacy?.retainSourcePhoto ?? false;

  return (
    <View style={styles.container}>
      <LinearGradient colors={['#F6FAFF', '#EEF4FF', '#FFFFFF']} style={StyleSheet.absoluteFill} />
      <SafeAreaView style={styles.safeArea} edges={['top', 'left', 'right']}>
        {/* Header */}
        <View style={styles.header}>
          <TouchableOpacity
            testID="mannequinBackBtn"
            style={styles.iconBtn}
            onPress={() => navigation.goBack()}
            accessibilityRole="button"
            accessibilityLabel={t('common.back', { defaultValue: 'Back' })}
          >
            <Ionicons name="chevron-back" size={22} color="#0A1931" />
          </TouchableOpacity>
          <View style={styles.headerCenter}>
            <ScaledText style={styles.headerTitle}>
              {t('mannequinTryOn.title', { defaultValue: 'Mannequin Studio' })}
            </ScaledText>
            <ScaledText style={styles.headerSubtitle}>
              {t('mannequinTryOn.subtitle', { defaultValue: 'Photo-derived body & multi-item layering' })}
            </ScaledText>
          </View>
          <TouchableOpacity
            testID="mannequinBodyProfileBtn"
            style={styles.iconBtn}
            onPress={() => navigation.navigate('BodyProfile')}
            accessibilityRole="button"
            accessibilityLabel={t('bodyProfile.title', { defaultValue: 'Body Profile' })}
          >
            <Ionicons name="body-outline" size={20} color="#0A1931" />
          </TouchableOpacity>
        </View>

        <ScrollView contentContainerStyle={styles.scrollContent} showsVerticalScrollIndicator={false}>
          {/* Photo-to-Mannequin Derivation Controls */}
          <View style={styles.card}>
            <View style={styles.rowBetween}>
              <View style={{ flex: 1 }}>
                <ScaledText style={styles.cardTitle}>
                  {t('mannequinTryOn.photoSectionTitle', { defaultValue: 'Your Photo-Derived Mannequin' })}
                </ScaledText>
                <ScaledText style={styles.cardHint}>
                  {t('mannequinTryOn.photoSectionHint', {
                    defaultValue: 'Upload a full-body photo to derive your proportions automatically — no manual entry needed.',
                  })}
                </ScaledText>
              </View>
              <View style={styles.methodPill} testID="mannequinMethodBadge">
                <ScaledText style={styles.methodPillText}>
                  {activeSpec.derivationMethod === 'cv_plus_vlm_v1'
                    ? 'CV + Vision'
                    : activeSpec.derivationMethod === 'cv_silhouette_v1'
                      ? 'Photo CV'
                      : 'Profile Estimate'}
                </ScaledText>
              </View>
            </View>

            <View style={styles.photoActionRow}>
              <TouchableOpacity
                testID="mannequinUploadPhotoBtn"
                style={styles.primaryBtn}
                onPress={() => void handlePickPhoto('library')}
                disabled={deriving}
                accessibilityRole="button"
              >
                {deriving ? (
                  <ActivityIndicator size="small" color="#FFFFFF" />
                ) : (
                  <Ionicons name="images-outline" size={18} color="#FFFFFF" />
                )}
                <ScaledText style={styles.primaryBtnText}>
                  {deriving
                    ? t('mannequinTryOn.analyzingPhoto', { defaultValue: 'Deriving...' })
                    : t('mannequinTryOn.uploadPhoto', { defaultValue: 'Upload Photo' })}
                </ScaledText>
              </TouchableOpacity>

              <TouchableOpacity
                testID="mannequinTakePhotoBtn"
                style={styles.secondaryBtn}
                onPress={() => void handlePickPhoto('camera')}
                disabled={deriving}
                accessibilityRole="button"
              >
                <Ionicons name="camera-outline" size={18} color="#0A1931" />
                <ScaledText style={styles.secondaryBtnText}>
                  {t('mannequinTryOn.takePhoto', { defaultValue: 'Camera' })}
                </ScaledText>
              </TouchableOpacity>
            </View>

            <View style={styles.privacyBanner} testID="mannequinPrivacyNotice">
              <Ionicons name="shield-checkmark-outline" size={14} color="#1E6F50" />
              <ScaledText style={styles.privacyText}>
                {retainSourcePhoto
                  ? t('mannequinTryOn.privacyRetainOn', {
                      defaultValue: 'Privacy: Source photo retention is enabled in Body Profile.',
                    })
                  : t('mannequinTryOn.privacyRetainOff', {
                      defaultValue: 'Privacy: Source photo is discarded immediately after derivation (retainSourcePhoto: false).',
                    })}
              </ScaledText>
            </View>

            {deriveNotice ? (
              <ScaledText testID="mannequinDeriveNotice" style={styles.noticeText}>
                {deriveNotice}
              </ScaledText>
            ) : null}
            {deriveError ? (
              <ScaledText testID="mannequinDeriveError" style={styles.errorText}>
                {deriveError}
              </ScaledText>
            ) : null}
          </View>

          {/* Live Parametric Canvas / Composite Preview */}
          <View style={styles.canvasCard}>
            <View style={styles.canvasToolbar}>
              <TouchableOpacity
                testID="mannequinToggleLandmarksBtn"
                style={[styles.chipBtn, showLandmarks && styles.chipBtnActive]}
                onPress={() => setShowLandmarks((v) => !v)}
                accessibilityRole="button"
              >
                <ScaledText style={[styles.chipBtnText, showLandmarks && styles.chipBtnTextActive]}>
                  {t('mannequinTryOn.landmarks', { defaultValue: 'Landmarks' })}
                </ScaledText>
              </TouchableOpacity>

              {compositeResult ? (
                <TouchableOpacity
                  testID="mannequinToggleCompositeBtn"
                  style={[styles.chipBtn, showComposite && styles.chipBtnActive]}
                  onPress={() => setShowComposite((v) => !v)}
                  accessibilityRole="button"
                >
                  <ScaledText style={[styles.chipBtnText, showComposite && styles.chipBtnTextActive]}>
                    {showComposite
                      ? t('mannequinTryOn.viewingComposite', { defaultValue: 'HD Composite' })
                      : t('mannequinTryOn.viewingLive', { defaultValue: 'Live Mannequin' })}
                  </ScaledText>
                </TouchableOpacity>
              ) : null}
            </View>

            <View style={styles.canvasCenter}>
              <MannequinCanvas
                testID="mannequin-tryon-canvas"
                mannequinSpec={activeSpec}
                garments={activeGarmentsList}
                compositeUri={compositeResult?.resultImage}
                showComposite={showComposite}
                showLandmarks={showLandmarks}
                width={276}
                height={368}
              />
            </View>

            {/* Proportion & Measurement Badges */}
            <View style={styles.metricsWrap} testID="mannequinMetricsBadges">
              <View style={styles.metricBadge}>
                <ScaledText style={styles.metricLabel}>Build</ScaledText>
                <ScaledText style={styles.metricValue}>{activeSpec.bodyType}</ScaledText>
              </View>
              <View style={styles.metricBadge}>
                <ScaledText style={styles.metricLabel}>Confidence</ScaledText>
                <ScaledText style={styles.metricValue}>
                  {activeSpec.confidence.overall} ({Math.round(activeSpec.confidence.score * 100)}%)
                </ScaledText>
              </View>
              <View style={styles.metricBadge}>
                <ScaledText style={styles.metricLabel}>Height</ScaledText>
                <ScaledText style={styles.metricValue}>{activeSpec.estimatedMeasurementsCm.heightCm} cm</ScaledText>
              </View>
              <View style={styles.metricBadge}>
                <ScaledText style={styles.metricLabel}>Shoulders</ScaledText>
                <ScaledText style={styles.metricValue}>{activeSpec.estimatedMeasurementsCm.shoulderWidthCm} cm</ScaledText>
              </View>
              <View style={styles.metricBadge}>
                <ScaledText style={styles.metricLabel}>Chest</ScaledText>
                <ScaledText style={styles.metricValue}>{activeSpec.estimatedMeasurementsCm.chestCm} cm</ScaledText>
              </View>
              <View style={styles.metricBadge}>
                <ScaledText style={styles.metricLabel}>Waist</ScaledText>
                <ScaledText style={styles.metricValue}>{activeSpec.estimatedMeasurementsCm.waistCm} cm</ScaledText>
              </View>
              <View style={styles.metricBadge}>
                <ScaledText style={styles.metricLabel}>Hips</ScaledText>
                <ScaledText style={styles.metricValue}>{activeSpec.estimatedMeasurementsCm.hipsCm} cm</ScaledText>
              </View>
              <View style={styles.metricBadge} testID="mannequinSkinToneBadge">
                <ScaledText style={styles.metricLabel}>Tone</ScaledText>
                <View style={styles.toneValueRow}>
                  <View
                    style={[
                      styles.toneSwatch,
                      { backgroundColor: activeSpec.appearance.skinToneHex || '#D8C8B8' },
                    ]}
                  />
                  <ScaledText style={styles.metricValue}>{activeSpec.appearance.undertone}</ScaledText>
                </View>
              </View>
            </View>

            {activeSpec.unknowns.length > 0 ? (
              <View style={styles.warningsBox} testID="mannequinUnknownsBanner">
                <Ionicons name="warning-outline" size={16} color="#9A3412" />
                <View style={{ flex: 1 }}>
                  <ScaledText style={styles.warningsTitle}>
                    {t('mannequinTryOn.unknownsTitle', { defaultValue: 'Derivation Caveats' })}
                  </ScaledText>
                  <ScaledText style={styles.warningsBody}>
                    {activeSpec.unknowns.map(formatUnknownLabel).join(' · ')}
                  </ScaledText>
                </View>
              </View>
            ) : null}

            {/* Render HD Server Composite */}
            <TouchableOpacity
              testID="mannequinRenderCompositeBtn"
              style={[styles.renderBtn, (renderingComposite || activeGarmentsList.length === 0) && styles.btnDisabled]}
              onPress={() => void handleRenderComposite()}
              disabled={renderingComposite || activeGarmentsList.length === 0}
              accessibilityRole="button"
            >
              {renderingComposite ? (
                <ActivityIndicator size="small" color="#FFFFFF" />
              ) : (
                <Ionicons name="sparkles-outline" size={18} color="#FFFFFF" />
              )}
              <ScaledText style={styles.primaryBtnText}>
                {renderingComposite
                  ? t('mannequinTryOn.renderingComposite', { defaultValue: 'Rendering HD Outfit...' })
                  : t('mannequinTryOn.renderComposite', { defaultValue: 'Render HD Outfit Composite' })}
              </ScaledText>
            </TouchableOpacity>

            {compositeResult ? (
              <ScaledText testID="mannequinCompositeMeta" style={styles.metaLine}>
                {t('mannequinTryOn.compositeLatency', {
                  defaultValue: 'Rendered in {{ms}} ms · Z-order: {{z}}',
                  ms: compositeResult.diagnostics.timingsMs.total,
                  z: compositeResult.zOrder.join(' → '),
                })}
              </ScaledText>
            ) : null}
            {renderError ? (
              <ScaledText testID="mannequinRenderError" style={styles.errorText}>
                {renderError}
              </ScaledText>
            ) : null}
          </View>

          {/* Multi-Slot Outfit Composer */}
          <View style={styles.card}>
            <View style={styles.rowBetween}>
              <ScaledText style={styles.cardTitle}>
                {t('mannequinTryOn.outfitSlotsTitle', { defaultValue: 'Outfit Layers' })}
              </ScaledText>
              <View style={styles.layerHeaderActions}>
                <ScaledText style={styles.cardHint}>
                  {t('mannequinTryOn.selectedCount', {
                    defaultValue: '{{count}} active',
                    count: activeGarmentsList.length,
                  })}
                </ScaledText>
                {activeGarmentsList.length > 1 ? (
                  <TouchableOpacity
                    testID="mannequinClearAllBtn"
                    onPress={handleClearAllSlots}
                    style={styles.clearAllBtn}
                    accessibilityRole="button"
                  >
                    <ScaledText style={styles.clearAllText}>
                      {t('common.clearAll', { defaultValue: 'Clear all' })}
                    </ScaledText>
                  </TouchableOpacity>
                ) : null}
              </View>
            </View>

            {/* Quick Active Outfit Summary Chips (one-tap toggle off) */}
            {activeGarmentsList.length > 0 ? (
              <ScrollView
                horizontal
                showsHorizontalScrollIndicator={false}
                contentContainerStyle={styles.activeChipsRow}
                testID="mannequinActiveGarmentChips"
              >
                {activeGarmentsList.map((g) => (
                  <TouchableOpacity
                    key={`active-${g.slot}-${g.id}`}
                    testID={`mannequinActiveChip-${g.slot}`}
                    style={styles.activeChip}
                    onPress={() => handleClearSlot(g.slot)}
                    accessibilityRole="button"
                    accessibilityLabel={`Remove ${g.name || g.slot}`}
                  >
                    <ScaledText style={styles.activeChipText} numberOfLines={1}>
                      {g.slot}: {g.name || g.slot}
                    </ScaledText>
                    <Ionicons name="close" size={13} color="#173A65" />
                  </TouchableOpacity>
                ))}
              </ScrollView>
            ) : null}

            {/* Slot Tabs */}
            <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.slotTabsRow}>
              {SLOTS.map((slot) => {
                const isSelectedTab = activeSlot === slot;
                const filled = selectedBySlot[slot];
                return (
                  <TouchableOpacity
                    key={slot}
                    testID={`mannequinSlotTab-${slot}`}
                    style={[
                      styles.slotTab,
                      isSelectedTab && styles.slotTabActive,
                      filled && !isSelectedTab && styles.slotTabFilled,
                    ]}
                    onPress={() => setActiveSlot(slot)}
                    accessibilityRole="tab"
                    accessibilityState={{ selected: isSelectedTab }}
                  >
                    <ScaledText
                      style={[
                        styles.slotTabText,
                        isSelectedTab && styles.slotTabTextActive,
                      ]}
                    >
                      {slot}
                      {filled ? ' ✓' : ''}
                    </ScaledText>
                  </TouchableOpacity>
                );
              })}
            </ScrollView>

            {/* Active Slot Controls (Tuck, Fit Intent, Clear) */}
            {activeSlotGarment ? (
              <View style={styles.activeSlotControls} testID="mannequinActiveSlotControls">
                <View style={styles.rowBetween}>
                  <ScaledText style={styles.activeSlotName} numberOfLines={1}>
                    {activeSlotGarment.name || activeSlot}
                  </ScaledText>
                  <TouchableOpacity
                    testID={`mannequinClearSlot-${activeSlot}`}
                    onPress={() => handleClearSlot(activeSlot)}
                    style={styles.clearBtn}
                    accessibilityRole="button"
                  >
                    <Ionicons name="close-circle-outline" size={16} color="#B91C1C" />
                    <ScaledText style={styles.clearBtnText}>
                      {t('common.remove', { defaultValue: 'Remove' })}
                    </ScaledText>
                  </TouchableOpacity>
                </View>

                <View style={styles.slotModifiersRow}>
                  <TouchableOpacity
                    testID={`mannequinFitIntent-${activeSlot}`}
                    style={styles.modifierPill}
                    onPress={() => handleCycleFitIntent(activeSlot)}
                    accessibilityRole="button"
                  >
                    <Ionicons name="resize-outline" size={14} color="#0A1931" />
                    <ScaledText style={styles.modifierText}>
                      Fit: {activeSlotGarment.fitIntent || 'regular'}
                    </ScaledText>
                  </TouchableOpacity>

                  {activeSlot === 'top' && activeTop ? (
                    <TouchableOpacity
                      testID="mannequinToggleTuckBtn"
                      style={[styles.modifierPill, activeTop.tuckPolicy === 'tucked' && styles.modifierPillActive]}
                      onPress={handleToggleTuck}
                      accessibilityRole="button"
                    >
                      <Ionicons
                        name="swap-vertical-outline"
                        size={14}
                        color={activeTop.tuckPolicy === 'tucked' ? '#FFFFFF' : '#0A1931'}
                      />
                      <ScaledText
                        style={[
                          styles.modifierText,
                          activeTop.tuckPolicy === 'tucked' && styles.modifierTextActive,
                        ]}
                      >
                        {activeTop.tuckPolicy === 'tucked' ? 'Tucked' : 'Untucked'}
                      </ScaledText>
                    </TouchableOpacity>
                  ) : null}
                </View>
              </View>
            ) : null}

            {/* Garment Picker Carousel for Active Slot */}
            {slotCatalogChoices.length === 0 ? (
              <View style={styles.emptySlotBox} testID={`mannequinEmptySlot-${activeSlot}`}>
                <Ionicons name="shirt-outline" size={20} color="#94A3B8" />
                <ScaledText style={styles.emptySlotText}>
                  {t('mannequinTryOn.emptySlot', {
                    defaultValue: 'No {{slot}} items found in your wardrobe or catalog yet.',
                    slot: activeSlot,
                  })}
                </ScaledText>
              </View>
            ) : (
              <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.pickerRow}>
                {slotCatalogChoices.map((option) => {
                  const isSelected = selectedBySlot[option.slot]?.id === option.id;
                  const imgSource =
                    typeof option.imageUri === 'number'
                      ? option.imageUri
                      : option.imageUri
                        ? { uri: option.imageUri }
                        : undefined;
                  return (
                    <TouchableOpacity
                      key={option.id}
                      testID={`mannequinPickGarment-${option.id}`}
                      style={[styles.pickerCard, isSelected && styles.pickerCardSelected]}
                      onPress={() => handleSelectGarment(option)}
                      accessibilityRole="button"
                      accessibilityState={{ selected: isSelected }}
                    >
                      <View style={styles.pickerThumbWrap}>
                        {imgSource ? (
                          <MediaImage source={imgSource} style={styles.pickerThumb} resizeMode="contain" />
                        ) : (
                          <Ionicons name="shirt-outline" size={28} color="#94A3B8" />
                        )}
                      </View>
                      <ScaledText style={styles.pickerName} numberOfLines={2}>
                        {option.name}
                      </ScaledText>
                      <ScaledText style={styles.pickerSource}>
                        {option.sourceLabel}
                      </ScaledText>
                    </TouchableOpacity>
                  );
                })}
              </ScrollView>
            )}
          </View>

          {/* Honest Fit Engine & Visualization Disclaimer */}
          <View style={styles.card}>
            <ScaledText style={styles.cardTitle}>
              {t('bodyProfile.fitPanelTitle', { defaultValue: 'Fit & Sizing Notes' })}
            </ScaledText>
            {fitAssessments.length === 0 ? (
              <ScaledText style={styles.cardHint}>
                {t('mannequinTryOn.fitEmpty', {
                  defaultValue: 'Add garments above to inspect estimated fit zones against your body profile.',
                })}
              </ScaledText>
            ) : (
              <View style={styles.fitList}>
                {fitAssessments.map(({ garment, assessment, isSeedProxy }) => (
                  <View key={`${garment.slot}-${garment.id}`} style={styles.fitItem}>
                    <View style={styles.rowBetween}>
                      <ScaledText style={styles.fitItemName}>{garment.name || garment.slot}</ScaledText>
                      <ScaledText style={styles.fitBadge}>
                        {assessment.overall.replace(/_/g, ' ')} · {assessment.confidence}
                      </ScaledText>
                    </View>
                    {assessment.zones.slice(0, 2).map((z, idx) => (
                      <ScaledText key={idx} style={styles.fitZoneNote}>
                        • {z.message}
                      </ScaledText>
                    ))}
                    {isSeedProxy ? (
                      <ScaledText style={styles.fitProxyNote}>
                        {t('mannequinTryOn.seedProxyNote', {
                          defaultValue: 'Estimated using standard category sizing (exact brand chart unknown).',
                        })}
                      </ScaledText>
                    ) : null}
                  </View>
                ))}
              </View>
            )}

            <View style={styles.disclaimerBox} testID="mannequinFitDisclaimer">
              <Ionicons name="information-circle-outline" size={16} color="#475569" />
              <ScaledText style={styles.disclaimerText}>{disclaimerText}</ScaledText>
            </View>
          </View>

          {/* Save Mannequin & Return Action */}
          <TouchableOpacity
            testID="mannequinSaveReturnBtn"
            style={styles.saveReturnBtn}
            onPress={handleSaveAndReturn}
            accessibilityRole="button"
          >
            <Ionicons name="checkmark-circle-outline" size={18} color="#0A1931" />
            <ScaledText style={styles.saveReturnText}>
              {t('mannequinTryOn.saveAndReturn', { defaultValue: 'Save Mannequin & Return' })}
            </ScaledText>
          </TouchableOpacity>
        </ScrollView>
      </SafeAreaView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#F6FAFF' },
  safeArea: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 10,
  },
  iconBtn: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: 'rgba(255,255,255,0.9)',
    borderWidth: 1,
    borderColor: 'rgba(23,58,101,0.1)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  headerCenter: { alignItems: 'center', flex: 1, paddingHorizontal: 8 },
  headerTitle: { fontSize: 18, fontWeight: '700', color: '#0A1931' },
  headerSubtitle: { fontSize: 12, color: '#64748B', marginTop: 2 },
  scrollContent: { padding: 16, paddingBottom: 48, gap: 16 },
  card: {
    backgroundColor: '#FFFFFF',
    borderRadius: 24,
    padding: 16,
    borderWidth: 1,
    borderColor: 'rgba(23,58,101,0.08)',
    gap: 12,
  },
  canvasCard: {
    backgroundColor: '#FFFFFF',
    borderRadius: 26,
    padding: 16,
    borderWidth: 1,
    borderColor: 'rgba(23,58,101,0.08)',
    gap: 12,
  },
  rowBetween: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  cardTitle: { fontSize: 16, fontWeight: '700', color: '#0A1931' },
  cardHint: { fontSize: 12, color: '#64748B', marginTop: 2 },
  methodPill: {
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 99,
    backgroundColor: '#EEF4FF',
  },
  methodPillText: { fontSize: 11, fontWeight: '700', color: '#173A65' },
  photoActionRow: { flexDirection: 'row', gap: 10 },
  primaryBtn: {
    flex: 1,
    minHeight: 46,
    borderRadius: 16,
    backgroundColor: '#0A1931',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingHorizontal: 12,
  },
  primaryBtnText: { color: '#FFFFFF', fontSize: 14, fontWeight: '700' },
  secondaryBtn: {
    minHeight: 46,
    borderRadius: 16,
    backgroundColor: '#F1F5F9',
    borderWidth: 1,
    borderColor: 'rgba(10,25,49,0.12)',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingHorizontal: 14,
  },
  secondaryBtnText: { color: '#0A1931', fontSize: 14, fontWeight: '600' },
  privacyBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#ECFDF5',
    paddingHorizontal: 10,
    paddingVertical: 8,
    borderRadius: 12,
  },
  privacyText: { flex: 1, fontSize: 11, color: '#1E6F50' },
  noticeText: { fontSize: 12, color: '#1E6F50', fontWeight: '600' },
  errorText: { fontSize: 12, color: '#B91C1C', fontWeight: '600' },
  canvasToolbar: { flexDirection: 'row', justifyContent: 'flex-end', gap: 8 },
  chipBtn: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 99,
    backgroundColor: '#F1F5F9',
  },
  chipBtnActive: { backgroundColor: '#0A1931' },
  chipBtnText: { fontSize: 12, fontWeight: '600', color: '#0A1931' },
  chipBtnTextActive: { color: '#FFFFFF' },
  canvasCenter: { alignItems: 'center', justifyContent: 'center' },
  metricsWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  metricBadge: {
    backgroundColor: '#F8FAFC',
    borderRadius: 12,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.08)',
  },
  metricLabel: { fontSize: 10, color: '#64748B', textTransform: 'uppercase' },
  metricValue: { fontSize: 12, fontWeight: '700', color: '#0A1931', textTransform: 'capitalize' },
  toneValueRow: { flexDirection: 'row', alignItems: 'center', gap: 5, marginTop: 1 },
  toneSwatch: {
    width: 12,
    height: 12,
    borderRadius: 6,
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.18)',
  },
  layerHeaderActions: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  clearAllBtn: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 8,
    backgroundColor: '#FEF2F2',
  },
  clearAllText: { fontSize: 11, fontWeight: '600', color: '#B91C1C' },
  activeChipsRow: { gap: 6, paddingVertical: 2 },
  activeChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 99,
    backgroundColor: '#EEF4FF',
    borderWidth: 1,
    borderColor: 'rgba(23,58,101,0.16)',
    maxWidth: 170,
  },
  activeChipText: { fontSize: 11, fontWeight: '600', color: '#173A65', textTransform: 'capitalize', flexShrink: 1 },
  emptySlotBox: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    padding: 12,
    borderRadius: 12,
    backgroundColor: '#F8FAFC',
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.06)',
  },
  emptySlotText: { flex: 1, fontSize: 12, color: '#64748B' },
  saveReturnBtn: {
    minHeight: 48,
    borderRadius: 16,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: 'rgba(10,25,49,0.18)',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  saveReturnText: { fontSize: 14, fontWeight: '700', color: '#0A1931' },
  warningsBox: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 8,
    backgroundColor: '#FFF7ED',
    borderRadius: 14,
    padding: 10,
    borderWidth: 1,
    borderColor: '#FED7AA',
  },
  warningsTitle: { fontSize: 12, fontWeight: '700', color: '#9A3412' },
  warningsBody: { fontSize: 11, color: '#9A3412', marginTop: 2 },
  renderBtn: {
    minHeight: 48,
    borderRadius: 16,
    backgroundColor: '#173A65',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  btnDisabled: { opacity: 0.5 },
  metaLine: { fontSize: 11, color: '#475569', textAlign: 'center' },
  slotTabsRow: { gap: 8, paddingVertical: 2 },
  slotTab: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 99,
    backgroundColor: '#F1F5F9',
  },
  slotTabActive: { backgroundColor: '#0A1931' },
  slotTabFilled: { backgroundColor: '#DBEAFE' },
  slotTabText: { fontSize: 13, fontWeight: '600', color: '#0A1931', textTransform: 'capitalize' },
  slotTabTextActive: { color: '#FFFFFF' },
  activeSlotControls: {
    backgroundColor: '#F8FAFC',
    borderRadius: 14,
    padding: 12,
    gap: 8,
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.08)',
  },
  activeSlotName: { flex: 1, fontSize: 14, fontWeight: '700', color: '#0A1931' },
  clearBtn: { flexDirection: 'row', alignItems: 'center', gap: 4 },
  clearBtnText: { fontSize: 12, fontWeight: '600', color: '#B91C1C' },
  slotModifiersRow: { flexDirection: 'row', gap: 8, flexWrap: 'wrap' },
  modifierPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 12,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.12)',
  },
  modifierPillActive: { backgroundColor: '#0A1931', borderColor: '#0A1931' },
  modifierText: { fontSize: 12, fontWeight: '600', color: '#0A1931', textTransform: 'capitalize' },
  modifierTextActive: { color: '#FFFFFF' },
  pickerRow: { gap: 10, paddingVertical: 4 },
  pickerCard: {
    width: 114,
    borderRadius: 16,
    padding: 8,
    backgroundColor: '#F8FAFC',
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.08)',
    alignItems: 'center',
    gap: 6,
  },
  pickerCardSelected: { borderColor: '#0A1931', borderWidth: 2, backgroundColor: '#EEF4FF' },
  pickerThumbWrap: {
    width: 82,
    height: 82,
    borderRadius: 12,
    backgroundColor: '#FFFFFF',
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  pickerThumb: { width: 78, height: 78 },
  pickerName: { fontSize: 11, fontWeight: '600', color: '#0A1931', textAlign: 'center', minHeight: 28 },
  pickerSource: { fontSize: 10, color: '#64748B', textTransform: 'uppercase' },
  fitList: { gap: 10 },
  fitItem: {
    backgroundColor: '#F8FAFC',
    borderRadius: 14,
    padding: 10,
    gap: 4,
  },
  fitItemName: { fontSize: 13, fontWeight: '700', color: '#0A1931' },
  fitBadge: { fontSize: 11, fontWeight: '600', color: '#173A65', textTransform: 'capitalize' },
  fitZoneNote: { fontSize: 12, color: '#334155' },
  fitProxyNote: { fontSize: 11, color: '#64748B', fontStyle: 'italic' },
  disclaimerBox: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 8,
    backgroundColor: '#F1F5F9',
    padding: 10,
    borderRadius: 12,
  },
  disclaimerText: { flex: 1, fontSize: 11, color: '#475569', lineHeight: 16 },
});
