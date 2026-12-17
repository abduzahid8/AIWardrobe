import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
  ScrollViewInstance,
  Share,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { useRoute, type RouteProp } from '@react-navigation/native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import * as FileSystem from 'expo-file-system/legacy';
import * as Haptics from 'expo-haptics';
import * as ImagePicker from 'expo-image-picker';
import * as MediaLibrary from 'expo-media-library';
import { useTranslation } from 'react-i18next';
import { Image as MediaImage } from '../src/components/MediaImage';
import MannequinCanvas from '../src/components/MannequinCanvas';
import MannequinFitControls from '../src/components/MannequinFitControls';
import { useAppNavigation } from '../hooks/useAppNavigation';
import type { MannequinTryOnInputItem, RootStackParamList } from '../navigation/types';
import {
  consentToPhotoAnalysis,
  deriveMannequinFromPhoto,
  mapCategoryToTryOnSlot,
  renderMultiGarmentOutfit,
  tryOnMessage,
} from '../src/services/mannequinService';
import { adjustFit, manualSpec, outfitPasses, toggleGarment, validSpec } from '../src/services/mannequinFit';
import { saveMannequin, restoreMannequin, syncProfile } from '../src/services/mannequinProfile';
import { wardrobeMediaReference } from '../src/services/wardrobeMedia';
import type {
  BodySpec3D,
  GarmentTryOnInput,
  MultiGarmentTryOnResult,
  TryOnGarmentSlot,
  TryOnMode,
} from '../src/types/mannequin';
import useAuthStore from '../store/auth';
import useBodyProfileStore, { selectActiveProfile } from '../store/bodyProfileStore';
import useWardrobeStore from '../store/wardrobeStore';
import { useSubscriptionGate } from '../src/hooks/useSubscriptionGate';

type Choice = GarmentTryOnInput & { preview: string | number };
type SourceTab = 'closet' | 'studio';
type SlotFilter = 'all' | 'top' | 'bottom' | 'layer' | 'dress';

const SUPABASE_WARDROBE_PATH_RE =
  /\/storage\/v1\/(?:object|render\/image)\/(?:authenticated|public|sign)\/wardrobe-images\//i;

function isVerifiedWardrobeUri(uri: string): boolean {
  if (!uri) return false;
  if (uri.startsWith('file://')) return true;
  if (wardrobeMediaReference(uri)) return true;
  return SUPABASE_WARDROBE_PATH_RE.test(uri);
}

function basic(id: string, name: string, slot: TryOnGarmentSlot, preview: number): Choice {
  return {
    id,
    name,
    slot,
    source: 'catalog',
    garmentPhotoType: 'flat-lay',
    imageUri: 'asset://' + id,
    preview,
  };
}

const STUDIO_SAMPLES: Choice[] = [
  basic('basic_white_tshirt', 'White tee', 'top', require('../assets/images/basic_white_tshirt.png')),
  basic('basic_brown_pants', 'Brown trousers', 'bottom', require('../assets/images/basic_brown_pants.png')),
  basic('basic_polo_navy', 'Navy polo', 'top', require('../assets/images/basic_polo_navy.png')),
  basic('basic_cardigan', 'Cardigan', 'layer', require('../assets/images/basic_cardigan.png')),
  basic(
    'basic_white_trousers',
    'Ivory trousers',
    'bottom',
    require('../assets/images/basic_white_trousers.png')
  ),
  basic('basic_sweater', 'Sweater', 'top', require('../assets/images/basic_sweater.png')),
  basic('basic_zip_hoodie', 'Zip hoodie', 'layer', require('../assets/images/basic_zip_hoodie.png')),
  basic('basic_polo_argyle', 'Argyle polo', 'top', require('../assets/images/basic_polo_argyle.png')),
  basic('basic_polo_brown', 'Brown polo', 'top', require('../assets/images/basic_polo_brown.png')),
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
  const candidateFields = [item.macroCategory, item.category, item.type, item.garmentType, item.subCategory];
  const outerwearHintRe =
    /\b(jacket|coat|blazer|cardigan|hoodie|trench|parka|overcoat|vest|gilet|outerwear)\b/i;

  for (const rawField of candidateFields) {
    const token = typeof rawField === 'string' ? rawField.trim().toLowerCase() : '';
    if (!token || token === 'other') continue;
    if (/^(shoes?|footwear|sneakers?|loafers?|boots?|heels?|sandals?)$/.test(token)) return 'shoes';
    if (/^(dress|dresses|gown|jumpsuit|romper)$/.test(token)) return 'dress';
    if (
      /^(outerwear|layer|jacket|coat|blazer|cardigan|hoodie|trench|parka|overcoat|vest|gilet)$/.test(token)
    ) {
      return 'layer';
    }
    if (/^(bottom|bottoms|lower_body|pants|trousers|jeans|chinos|skirt|shorts|leggings)$/.test(token)) {
      return 'bottom';
    }
    if (
      /^(accessory|accessories|hat|cap|beanie|scarf|belt|bag|handbag|tote|backpack|watch|sunglasses|tie)$/.test(
        token
      )
    ) {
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
    item.name
  );
}

function toVerifiedChoice(item: MannequinTryOnInputItem, source?: 'user' | 'catalog'): {
  choice?: Choice;
  unverifiedShop?: boolean;
} {
  const slot = resolveSlotForInputItem(item);
  if (slot === 'shoes' || slot === 'accessory') return {};
  const preview = resolveInitialItemImage(item);
  if (typeof preview === 'number') {
    const sample = STUDIO_SAMPLES.find((g) => g.preview === preview);
    return sample ? { choice: sample } : {};
  }
  if (!preview || !item.id) return {};
  if (preview.startsWith('asset://')) {
    const sample = STUDIO_SAMPLES.find((g) => g.imageUri === preview);
    return sample ? { choice: sample } : {};
  }
  if (isVerifiedWardrobeUri(preview)) {
    return {
      choice: {
        id: String(item.id),
        name: item.name || item.subCategory || slot,
        slot,
        imageUri: preview,
        preview,
        source: source === 'catalog' ? 'user' : source || 'user',
        garmentPhotoType: 'auto',
      },
    };
  }
  // Unverified third-party shop catalog URL: never pre-select or send to Worker.
  return { unverifiedShop: true };
}

function parseRouteItems(params: RootStackParamList['MannequinTryOn']) {
  const verified: Choice[] = [];
  let hasUnverifiedShop = false;

  for (const g of params?.initialGarments ?? []) {
    const basicSample = STUDIO_SAMPLES.find((s) => s.imageUri === g.imageUri);
    if (basicSample) {
      verified.push(basicSample);
      continue;
    }
    const res = toVerifiedChoice({ ...g, imageUrl: g.imageUri }, g.source);
    if (res.choice) verified.push(res.choice);
    if (res.unverifiedShop) hasUnverifiedShop = true;
  }

  for (const item of params?.initialItems ?? []) {
    const res = toVerifiedChoice(item);
    if (res.choice) verified.push(res.choice);
    if (res.unverifiedShop) hasUnverifiedShop = true;
  }

  return { verified, hasUnverifiedShop };
}

const slotFilters: SlotFilter[] = ['all', 'top', 'bottom', 'layer', 'dress'];

export default function MannequinTryOnScreen() {
  const { t } = useTranslation();
  const { params } = useRoute<RouteProp<RootStackParamList, 'MannequinTryOn'>>();
  const nav = useAppNavigation();
  const { width, height } = useWindowDimensions();
  const userId = useAuthStore((state) => state.user?.id);
  const accessToken = useAuthStore((state) => state.session?.access_token);
  const active = useBodyProfileStore(selectActiveProfile);
  const profile = active?.userId === userId ? active : undefined;
  const wardrobe = useWardrobeStore((state) => state.items);
  const { requireFeature } = useSubscriptionGate();

  const defaults = useMemo(
    () =>
      manualSpec('male', profile?.bodyType, profile?.heightConfirmed ? profile.height.valueCm : undefined),
    [profile?.bodyType, profile?.heightConfirmed, profile?.height.valueCm]
  );
  const spec = validSpec(profile?.mannequinSpec) ? profile.mannequinSpec : defaults;

  const routeParsed = useMemo(() => parseRouteItems(params), [params]);
  const closetChoices = useMemo(() => {
    const items: Choice[] = [];
    const seen = new Set<string>();
    for (const item of wardrobe) {
      const res = toVerifiedChoice(
        {
          id: String(item.id),
          name: item.name,
          category: item.category,
          subCategory: item.subCategory,
          imageUrl: item.imageUrl,
          thumbnailUrl: item.thumbnailUrl,
        },
        'user'
      );
      if (res.choice && !seen.has(res.choice.id)) {
        seen.add(res.choice.id);
        items.push(res.choice);
      }
    }
    return items;
  }, [wardrobe]);

  const localizedSamples = useMemo(
    () =>
      STUDIO_SAMPLES.map((s) => ({
        ...s,
        name: t(`mannequinTryOn.samples.${s.id}`, { defaultValue: s.name }),
      })),
    [t]
  );

  const [tryOnMode, setTryOnMode] = useState<TryOnMode>('studio');
  const [personPhotoUri, setPersonPhotoUri] = useState<string | null>(null);
  const [pieces, setPieces] = useState<Choice[]>(() => outfitPasses(routeParsed.verified));
  const [single, setSingle] = useState(false);
  const [tab, setTab] = useState<'outfit' | 'fit'>('outfit');
  const [sourceTab, setSourceTab] = useState<SourceTab>(() =>
    closetChoices.length > 0 ? 'closet' : 'studio'
  );
  const [slotFilter, setSlotFilter] = useState<SlotFilter>('all');
  const [busyMode, setBusyMode] = useState<'drape' | 'derive' | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [error, setError] = useState('');
  const [saveNotice, setSaveNotice] = useState('');
  const [render, setRender] = useState<{ key: string; data: MultiGarmentTryOnResult }>();
  const [savedUrl, setSavedUrl] = useState('');
  const [isSavingLook, setIsSavingLook] = useState(false);
  const [isSharingLook, setIsSharingLook] = useState(false);
  const [consentPrompt, setConsentPrompt] = useState<'studio' | 'personal' | null>(null);

  const scroll = useRef<ScrollViewInstance>(null);
  const inProgress = useRef(false);
  const autoOpened = useRef(false);
  const latestEdit = useRef(0);
  const consentResolver = useRef<((accepted: boolean) => void) | null>(null);
  const cachedShareFile = useRef<{ url: string; localUri: string } | null>(null);

  useEffect(() => {
    setPieces(outfitPasses(routeParsed.verified));
    setSingle(false);
    setRender(undefined);
    setError('');
  }, [routeParsed.verified, userId]);

  useEffect(() => {
    if (closetChoices.length > 0 && routeParsed.verified.every((v) => v.source === 'user')) {
      setSourceTab('closet');
    } else if (closetChoices.length === 0) {
      setSourceTab('studio');
    }
  }, [closetChoices.length, routeParsed.verified]);

  useEffect(() => {
    if (userId && !validSpec(profile?.mannequinSpec)) {
      void restoreMannequin(userId).catch(() => undefined);
    }
  }, [userId, profile?.mannequinSpec]);

  useEffect(() => {
    if (!busyMode) {
      setElapsedSeconds(0);
      return;
    }
    const timer = setInterval(() => {
      setElapsedSeconds((sec) => sec + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [busyMode]);

  const busyLabel = useMemo(() => {
    if (!busyMode) return '';
    if (busyMode === 'derive') return t('mannequinTryOn.stages.analyzing');
    if (elapsedSeconds < 4) return t('mannequinTryOn.stages.preparing');
    if (elapsedSeconds < 12) return t('mannequinTryOn.stages.styling');
    return t('mannequinTryOn.stages.finishing');
  }, [busyMode, elapsedSeconds, t]);

  const apply = useCallback(
    (next: BodySpec3D) => {
      if (!userId || useAuthStore.getState().user?.id !== userId) return;
      setError('');
      setRender(undefined);
      const id = saveMannequin(userId, next);
      const revision = ++latestEdit.current;
      setSaveNotice(t('mannequinTryOn.fit.saving'));
      setTimeout(async () => {
        if (latestEdit.current !== revision) return;
        const outcome = await syncProfile(id);
        if (revision === latestEdit.current) {
          setSaveNotice(
            outcome === 'synced'
              ? t('mannequinTryOn.fit.saved')
              : outcome === 'needsHeight'
                ? t('mannequinTryOn.fit.savedNeedsHeight')
                : t('mannequinTryOn.fit.savedLocalOnly')
          );
        }
      }, 350);
    },
    [userId, t]
  );

  const ensureTryOnConsent = useCallback(
    async (mode: TryOnMode): Promise<boolean> => {
      if (!userId) return false;
      const storageKey =
        mode === 'personal' ? `tryon_personal_consent_v1_${userId}` : `tryon_consent_v1_${userId}`;
      try {
        const stored = await AsyncStorage.getItem(storageKey);
        if (stored === 'true') return true;
      } catch {
        // Proceed to explicit prompt if storage read fails.
      }
      const accepted = await new Promise<boolean>((resolve) => {
        consentResolver.current = resolve;
        setConsentPrompt(mode);
      });
      if (accepted) {
        try {
          await AsyncStorage.setItem(storageKey, 'true');
        } catch {
          // Non-fatal; user explicitly consented for this session.
        }
      }
      return accepted;
    },
    [userId]
  );

  const resolveConsent = useCallback((accepted: boolean) => {
    setConsentPrompt(null);
    consentResolver.current?.(accepted);
    consentResolver.current = null;
  }, []);

  const pickPersonalPhoto = useCallback(
    async (camera = false) => {
      if (inProgress.current) return;
      inProgress.current = true;
      try {
        if (camera && !(await ImagePicker.requestCameraPermissionsAsync()).granted) {
          setError(t('mannequinTryOn.cameraPermission'));
          return;
        }
        const launch = camera ? ImagePicker.launchCameraAsync : ImagePicker.launchImageLibraryAsync;
        const photo = await launch({ mediaTypes: ['images'], quality: 0.9 });
        if (photo.canceled || !photo.assets[0]?.uri) return;
        setPersonPhotoUri(photo.assets[0].uri);
        setTryOnMode('personal');
        setRender(undefined);
        setError('');
      } catch (e) {
        setError(tryOnMessage(e, t));
      } finally {
        inProgress.current = false;
      }
    },
    [t]
  );

  const analyzePhotoForFit = useCallback(
    async (camera = false) => {
      if (inProgress.current) return;
      inProgress.current = true;
      try {
        const genderModel = await consentToPhotoAnalysis(false, t);
        if (!genderModel) return;
        if (camera && !(await ImagePicker.requestCameraPermissionsAsync()).granted) {
          setError(t('mannequinTryOn.cameraPermission'));
          return;
        }
        const launch = camera ? ImagePicker.launchCameraAsync : ImagePicker.launchImageLibraryAsync;
        const photo = await launch({ mediaTypes: ['images'], quality: 0.9 });
        if (photo.canceled || !photo.assets[0]?.uri) return;
        setError('');
        setBusyMode('derive');
        const { bodySpec } = await deriveMannequinFromPhoto({
          photoUri: photo.assets[0].uri,
          genderModel,
          heightCm: profile?.heightConfirmed ? profile.height.valueCm : undefined,
          photoProcessingConsent: true,
          useVlmRefinement: false,
        });
        apply(bodySpec);
        setTab('fit');
        scroll.current?.scrollTo({ y: 0 });
      } catch (e) {
        setError(tryOnMessage(e, t));
      } finally {
        inProgress.current = false;
        setBusyMode(null);
      }
    },
    [profile?.heightConfirmed, profile?.height.valueCm, apply, t]
  );

  useEffect(() => {
    if (params?.autoOpenPhotoPicker && !autoOpened.current) {
      autoOpened.current = true;
      void analyzePhotoForFit();
    }
  }, [params?.autoOpenPhotoPicker, analyzePhotoForFit]);

  const key = JSON.stringify([
    userId,
    tryOnMode,
    tryOnMode === 'personal' ? personPhotoUri : spec.mannequinBucketId,
    pieces.map((g) => [g.id, g.slot, g.source, g.imageUri]),
  ]);
  const result = render?.key === key ? render.data : null;

  const drape = async () => {
    if (inProgress.current || !pieces.length || !requireFeature('tryOns')) return;
    if (tryOnMode === 'personal' && !personPhotoUri) {
      void pickPersonalPhoto(false);
      return;
    }
    inProgress.current = true;
    try {
      const allowed = await ensureTryOnConsent(tryOnMode);
      if (!allowed || useAuthStore.getState().user?.id !== userId) return;
      setBusyMode('drape');
      setError('');
      scroll.current?.scrollTo({ y: 0 });
      const data = await renderMultiGarmentOutfit({
        mannequinSpec: spec,
        mode: tryOnMode,
        personPhotoUri: tryOnMode === 'personal' ? personPhotoUri || undefined : undefined,
        photoProcessingConsent: true,
        garments: pieces,
      });
      setRender({ key, data });
      setSavedUrl('');
      void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success).catch(() => undefined);
      scroll.current?.scrollTo({ y: 0 });
    } catch (e) {
      setError(tryOnMessage(e, t));
    } finally {
      inProgress.current = false;
      setBusyMode(null);
    }
  };

  const downloadResultToCache = useCallback(
    async (url: string): Promise<string> => {
      if (cachedShareFile.current?.url === url) {
        return cachedShareFile.current.localUri;
      }
      const cacheDir = FileSystem.cacheDirectory || '';
      const target = `${cacheDir}tryon-look-${Date.now()}.webp`;
      const headers = accessToken ? { Authorization: `Bearer ${accessToken}` } : undefined;
      const downloaded = await FileSystem.downloadAsync(url, target, headers ? { headers } : undefined);
      cachedShareFile.current = { url, localUri: downloaded.uri };
      return downloaded.uri;
    },
    [accessToken]
  );

  const handleSaveLook = useCallback(async () => {
    const url = result?.resultUrl;
    if (!url || isSavingLook) return;
    setIsSavingLook(true);
    try {
      const perm = await MediaLibrary.requestPermissionsAsync();
      if (!perm.granted) {
        setError(t('mannequinTryOn.mediaPermission'));
        return;
      }
      const localUri = await downloadResultToCache(url);
      await MediaLibrary.saveToLibraryAsync(localUri);
      setSavedUrl(url);
      void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success).catch(() => undefined);
    } catch {
      setError(t('mannequinTryOn.saveFailed'));
    } finally {
      setIsSavingLook(false);
    }
  }, [result?.resultUrl, isSavingLook, downloadResultToCache, t]);

  const handleShareLook = useCallback(async () => {
    const url = result?.resultUrl;
    if (!url || isSharingLook) return;
    setIsSharingLook(true);
    try {
      const localUri = await downloadResultToCache(url);
      await Share.share({ url: localUri });
    } catch {
      setError(t('mannequinTryOn.shareFailed'));
    } finally {
      setIsSharingLook(false);
    }
  }, [result?.resultUrl, isSharingLook, downloadResultToCache, t]);

  function change(items: Choice[]) {
    setPieces(items);
    setRender(undefined);
    setError('');
  }

  const activeSourceList = useMemo(() => {
    const base = sourceTab === 'closet' ? closetChoices : localizedSamples;
    if (slotFilter === 'all') return base;
    return base.filter((item) => item.slot === slotFilter);
  }, [sourceTab, closetChoices, localizedSamples, slotFilter]);

  const editing = tab === 'fit';
  const heroWidth = width - 32;
  const heroMaxHeight = Math.min(Math.round(height * 0.46), Math.round(heroWidth * 1.25));
  const canvasHeight = editing ? Math.round(heroMaxHeight * 0.72) : heroMaxHeight;
  const canvasWidth = editing ? Math.round((canvasHeight * 3) / 4) : heroWidth;
  const busy = !!busyMode;

  const ctaLabel =
    busyLabel ||
    (tab === 'fit'
      ? t('mannequinTryOn.chooseOutfit')
      : single
        ? t('mannequinTryOn.drapeItem')
        : t('mannequinTryOn.drapeOutfit'));

  return (
    <SafeAreaView style={s.root}>
      <View style={s.header}>
        <Pressable
          testID="mannequinBackBtn"
          accessibilityLabel={t('mannequinTryOn.back')}
          accessibilityRole="button"
          style={s.icon}
          onPress={() => (nav.canGoBack() ? nav.goBack() : nav.navigate('BodyProfile'))}
        >
          <Ionicons name="chevron-back" size={23} color="#152D40" />
        </Pressable>
        <Text style={s.title}>{t('mannequinTryOn.screenTitle')}</Text>
        <Pressable
          testID="mannequinBodyProfileBtn"
          accessibilityLabel={t('mannequinTryOn.bodyProfile')}
          accessibilityRole="button"
          style={s.icon}
          onPress={() => nav.navigate('BodyProfile')}
        >
          <Ionicons name="person-outline" size={21} color="#152D40" />
        </Pressable>
      </View>

      <ScrollView ref={scroll} contentContainerStyle={s.content}>
        <View style={s.modeRow}>
          <View style={s.modeSwitcher}>
            <Pressable
              testID="modeStudioBtn"
              accessibilityRole="button"
              accessibilityState={{ selected: tryOnMode === 'studio' }}
              style={[s.modePill, tryOnMode === 'studio' && s.modePillActive]}
              onPress={() => {
                setTryOnMode('studio');
                setRender(undefined);
                setError('');
              }}
            >
              <Text
                numberOfLines={1}
                style={[s.modePillText, tryOnMode === 'studio' && s.modePillTextActive]}
              >
                {t('mannequinTryOn.modeStudio')}
              </Text>
            </Pressable>
            <Pressable
              testID="modePersonalBtn"
              accessibilityRole="button"
              accessibilityState={{ selected: tryOnMode === 'personal' }}
              style={[s.modePill, tryOnMode === 'personal' && s.modePillActive]}
              onPress={() => {
                setTryOnMode('personal');
                setTab('outfit');
                setRender(undefined);
                setError('');
              }}
            >
              <Text
                numberOfLines={1}
                style={[s.modePillText, tryOnMode === 'personal' && s.modePillTextActive]}
              >
                {t('mannequinTryOn.modePersonal')}
              </Text>
            </Pressable>
          </View>

          {tryOnMode === 'studio' ? (
            <View style={s.genderToggle}>
              {(['male', 'female'] as const).map((g) => (
                <Pressable
                  key={g}
                  testID={`quickModel-${g}`}
                  accessibilityRole="button"
                  accessibilityState={{ selected: spec.genderModel === g }}
                  style={[s.genderChip, spec.genderModel === g && s.genderChipActive]}
                  onPress={() => apply(adjustFit(spec, { genderModel: g }))}
                >
                  <Text
                    numberOfLines={1}
                    style={[s.genderText, spec.genderModel === g && s.genderTextActive]}
                  >
                    {t(`mannequinTryOn.${g}`)}
                  </Text>
                </Pressable>
              ))}
            </View>
          ) : (
            <View style={s.genderToggle}>
              <Pressable
                testID="personalPickPhotoBtn"
                style={s.genderChip}
                onPress={() => void pickPersonalPhoto(false)}
              >
                <Text style={s.genderText}>
                  {personPhotoUri ? t('mannequinTryOn.changePhoto') : t('mannequinTryOn.choosePhoto')}
                </Text>
              </Pressable>
            </View>
          )}
        </View>

        <MannequinCanvas
          testID="mannequin-tryon-canvas"
          mannequinSpec={spec}
          mode={tryOnMode}
          personPhotoUri={personPhotoUri}
          compositeUri={editing ? null : result?.resultUrl}
          width={canvasWidth}
          height={canvasHeight}
          prefetchFit={tab === 'fit'}
          isBusy={busy}
          busyLabel={busyLabel}
          elapsedSeconds={elapsedSeconds}
          isSaving={isSavingLook}
          isSaved={!!result?.resultUrl && savedUrl === result.resultUrl}
          isSharing={isSharingLook}
          onSaveLook={() => void handleSaveLook()}
          onShareLook={() => void handleShareLook()}
          onPickPhoto={() => void pickPersonalPhoto(false)}
          onTakePhoto={() => void pickPersonalPhoto(true)}
        />

        <View style={s.tabs}>
          {(['outfit', 'fit'] as const).map((keyName) => (
            <Pressable
              key={keyName}
              accessibilityRole="tab"
              accessibilityState={{ selected: tab === keyName }}
              testID={keyName === 'outfit' ? 'outfitTab' : 'fitTab'}
              onPress={() => {
                setTab(keyName);
                scroll.current?.scrollTo({ y: 0 });
              }}
              style={[s.tab, tab === keyName && s.underline]}
            >
              <Text style={[s.heading, tab !== keyName && s.muted]}>
                {t(`mannequinTryOn.tabs.${keyName}`)}
              </Text>
            </Pressable>
          ))}
        </View>

        <View pointerEvents={busy ? 'none' : 'auto'} style={s.section}>
          {tab === 'fit' ? (
            <>
              <MannequinFitControls
                spec={spec}
                onChange={apply}
                busy={busy}
                onAnalyzePhoto={() => void analyzePhotoForFit(false)}
                onAnalyzeCamera={() => void analyzePhotoForFit(true)}
              />
              {!!saveNotice && (
                <Pressable onPress={() => nav.navigate('BodyProfile')}>
                  <Text style={s.link}>{saveNotice}</Text>
                </Pressable>
              )}
              {spec.source !== 'manual' && (
                <Text testID="mannequinUnknownsBanner" style={s.note}>
                  {t('mannequinTryOn.fit.lowerBodyConfidence', {
                    level: t(
                      spec.confidence.lowerBody === 'high'
                        ? 'mannequinTryOn.confidenceHigh'
                        : spec.confidence.lowerBody === 'medium'
                          ? 'mannequinTryOn.confidenceMedium'
                          : 'mannequinTryOn.confidenceLow'
                    ),
                  })}
                  {spec.unknowns.length ? '\n' + t('mannequinTryOn.fitAccuracyNote') : ''}
                </Text>
              )}
            </>
          ) : (
            <>
              {routeParsed.hasUnverifiedShop && (
                <View style={s.banner} testID="shopRightsBanner">
                  <Ionicons name="information-circle-outline" size={18} color="#173A55" />
                  <View style={s.bannerBody}>
                    <Text style={s.bannerText}>{t('mannequinTryOn.shopRightsBanner')}</Text>
                    <View style={s.bannerActions}>
                      <Pressable
                        style={s.bannerBtn}
                        onPress={() => setSourceTab('closet')}
                      >
                        <Text style={s.bannerBtnText}>{t('mannequinTryOn.jumpToCloset')}</Text>
                      </Pressable>
                      <Pressable
                        style={s.bannerBtn}
                        onPress={() => setSourceTab('studio')}
                      >
                        <Text style={s.bannerBtnText}>{t('mannequinTryOn.jumpToStudio')}</Text>
                      </Pressable>
                    </View>
                  </View>
                </View>
              )}

              <View style={s.between}>
                <View style={s.segment}>
                  {(['closet', 'studio'] as const).map((src) => (
                    <Pressable
                      key={src}
                      testID={src === 'closet' ? 'sourceClosetTab' : 'sourceStudioTab'}
                      accessibilityRole="button"
                      accessibilityState={{ selected: sourceTab === src }}
                      style={[s.mode, sourceTab === src && s.modeActive]}
                      onPress={() => setSourceTab(src)}
                    >
                      <Text style={s.label}>{t(`mannequinTryOn.sources.${src}`)}</Text>
                    </Pressable>
                  ))}
                </View>

                <View style={s.rightTools}>
                  <View style={s.segment}>
                    {[true, false].map((isSingle) => (
                      <Pressable
                        key={String(isSingle)}
                        testID={isSingle ? 'singleMode' : 'multiMode'}
                        accessibilityRole="button"
                        accessibilityState={{ selected: single === isSingle }}
                        style={[s.modeCompact, single === isSingle && s.modeActive]}
                        onPress={() => {
                          setSingle(isSingle);
                          if (isSingle) change(pieces.slice(-1));
                        }}
                      >
                        <Text style={s.labelSmall}>
                          {isSingle ? t('mannequinTryOn.singleItem') : t('mannequinTryOn.multiOutfit')}
                        </Text>
                      </Pressable>
                    ))}
                  </View>
                  <Pressable testID="mannequinClearAllBtn" onPress={() => change([])} hitSlop={10}>
                    <Text style={s.link}>{t('mannequinTryOn.clear')}</Text>
                  </Pressable>
                </View>
              </View>

              <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={s.filterRow}>
                {slotFilters.map((slot) => (
                  <Pressable
                    key={slot}
                    testID={`slotFilter-${slot}`}
                    accessibilityRole="button"
                    accessibilityState={{ selected: slotFilter === slot }}
                    style={[s.filterPill, slotFilter === slot && s.filterPillActive]}
                    onPress={() => setSlotFilter(slot)}
                  >
                    <Text style={[s.filterText, slotFilter === slot && s.filterTextActive]}>
                      {t(`mannequinTryOn.filters.${slot}`)}
                    </Text>
                  </Pressable>
                ))}
              </ScrollView>

              {activeSourceList.length > 0 ? (
                <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={s.rail}>
                  {activeSourceList.map((item) => {
                    const selected = pieces.some((p) => p.id === item.id);
                    return (
                      <Pressable
                        key={item.id}
                        testID={'mannequinPickGarment-' + item.id}
                        accessibilityRole="button"
                        accessibilityState={{ selected }}
                        style={s.choice}
                        onPress={() => change(toggleGarment(pieces, item, single))}
                      >
                        <View style={[s.tile, selected && s.chosen]}>
                          <MediaImage
                            style={s.thumb}
                            source={typeof item.preview === 'string' ? { uri: item.preview } : item.preview}
                            resizeMode="contain"
                          />
                          {selected && (
                            <View style={s.check}>
                              <Ionicons name="checkmark" size={15} color="#FFF" />
                            </View>
                          )}
                        </View>
                        <Text style={s.itemName} numberOfLines={2}>
                          {item.name}
                        </Text>
                      </Pressable>
                    );
                  })}
                </ScrollView>
              ) : (
                <View style={s.emptyBox}>
                  <Text style={s.note}>
                    {sourceTab === 'closet' && closetChoices.length === 0
                      ? t('mannequinTryOn.emptyCloset')
                      : t('mannequinTryOn.emptyFilter')}
                  </Text>
                </View>
              )}

              <View style={s.chips} testID="mannequinActiveGarmentChips">
                {pieces.length ? (
                  pieces.map((item) => (
                    <Pressable
                      key={item.id}
                      style={s.chip}
                      testID={'mannequinActiveChip-' + item.slot}
                      onPress={() => change(pieces.filter((g) => g.id !== item.id))}
                    >
                      <Text numberOfLines={1} style={s.label}>
                        {item.name} ×
                      </Text>
                    </Pressable>
                  ))
                ) : (
                  <Text style={s.note}>{t('mannequinTryOn.pickGarmentHint')}</Text>
                )}
              </View>

              <Text style={s.note}>{t('mannequinTryOn.layeringNote')}</Text>
            </>
          )}

          <Text style={s.note} testID="mannequinFitDisclaimer">
            {t('mannequinTryOn.fitDisclaimer')}
          </Text>
        </View>
      </ScrollView>

      <View style={s.footer}>
        {!!error && (
          <Text accessibilityRole="alert" style={s.error} testID="mannequinRenderError">
            {error}
          </Text>
        )}
        <Pressable
          testID="mannequinRenderCompositeBtn"
          accessibilityRole="button"
          disabled={busy || (tab === 'outfit' && !pieces.length)}
          style={[s.primary, !busy && tab === 'outfit' && !pieces.length && s.disabled]}
          onPress={() => (tab === 'outfit' ? void drape() : setTab('outfit'))}
        >
          {busy && <ActivityIndicator color="#FFF" />}
          <Text style={s.primaryLabel}>{ctaLabel}</Text>
        </Pressable>
      </View>

      <Modal
        visible={consentPrompt !== null}
        transparent
        animationType="fade"
        onRequestClose={() => resolveConsent(false)}
      >
        <View style={s.modalBackdrop}>
          <View style={s.modalCard} testID="tryOnConsentModal">
            <Text style={s.modalTitle}>
              {consentPrompt === 'personal'
                ? t('mannequinTryOn.consent.personalTitle')
                : t('mannequinTryOn.consent.studioTitle')}
            </Text>
            <Text style={s.modalBody}>
              {consentPrompt === 'personal'
                ? t('mannequinTryOn.consent.personalBody')
                : t('mannequinTryOn.consent.studioBody')}
            </Text>
            <View style={s.modalActions}>
              <Pressable
                style={s.modalCancel}
                testID="consentCancelBtn"
                onPress={() => resolveConsent(false)}
              >
                <Text style={s.modalCancelText}>{t('mannequinTryOn.consent.cancel')}</Text>
              </Pressable>
              <Pressable
                style={s.modalAgree}
                testID="consentAgreeBtn"
                onPress={() => resolveConsent(true)}
              >
                <Text style={s.modalAgreeText}>{t('mannequinTryOn.consent.agree')}</Text>
              </Pressable>
            </View>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#FFF' },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 16,
    paddingVertical: 8,
  },
  title: { color: '#102A40', fontWeight: '700', fontSize: 20, letterSpacing: -0.4 },
  icon: {
    height: 40,
    width: 40,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#F2F5F7',
  },
  content: { paddingHorizontal: 16, paddingVertical: 8, gap: 12 },
  modeRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 6,
  },
  modeSwitcher: {
    flexDirection: 'row',
    flexShrink: 1,
    backgroundColor: '#EDF1F4',
    borderRadius: 999,
    padding: 2,
  },
  modePill: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 999,
  },
  modePillActive: {
    backgroundColor: '#122F45',
  },
  modePillText: { fontSize: 12, fontWeight: '600', color: '#475F70' },
  modePillTextActive: { color: '#FFF' },
  genderToggle: {
    flexDirection: 'row',
    flexShrink: 0,
    gap: 4,
  },
  genderChip: {
    paddingHorizontal: 8,
    paddingVertical: 6,
    borderRadius: 999,
    backgroundColor: '#F2F5F7',
  },
  genderChipActive: {
    backgroundColor: '#DCE8F0',
  },
  genderText: { fontSize: 11.5, fontWeight: '600', color: '#475F70' },
  genderTextActive: { color: '#122F45' },
  section: { gap: 12 },
  tabs: { flexDirection: 'row', borderBottomWidth: 1, borderColor: '#DFE5E8' },
  tab: { alignItems: 'center', flex: 1, paddingVertical: 11 },
  underline: { borderBottomColor: '#18374D', borderBottomWidth: 2 },
  heading: { fontSize: 15, color: '#142F43', fontWeight: '700' },
  muted: { color: '#6D7E8E' },
  banner: {
    flexDirection: 'row',
    gap: 10,
    backgroundColor: '#F2F6FA',
    borderRadius: 14,
    padding: 12,
    borderWidth: 1,
    borderColor: '#DCE6EE',
  },
  bannerBody: { flex: 1, gap: 8 },
  bannerText: { fontSize: 13, lineHeight: 18, color: '#243F54' },
  bannerActions: { flexDirection: 'row', gap: 8 },
  bannerBtn: {
    backgroundColor: '#FFF',
    borderWidth: 1,
    borderColor: '#C9D6E0',
    borderRadius: 10,
    paddingHorizontal: 10,
    paddingVertical: 6,
  },
  bannerBtnText: { fontSize: 12, fontWeight: '600', color: '#173A55' },
  between: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    flexWrap: 'wrap',
  },
  rightTools: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  segment: { flexDirection: 'row', padding: 3, borderRadius: 18, backgroundColor: '#EDF1F4' },
  mode: { paddingHorizontal: 12, paddingVertical: 7, borderRadius: 15 },
  modeCompact: { paddingHorizontal: 10, paddingVertical: 6, borderRadius: 14 },
  modeActive: { backgroundColor: 'white' },
  label: { fontWeight: '600', fontSize: 13, color: '#173A55' },
  labelSmall: { fontWeight: '600', fontSize: 12, color: '#173A55' },
  link: { fontSize: 13, fontWeight: '600', color: '#17617C' },
  filterRow: { gap: 6 },
  filterPill: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 999,
    backgroundColor: '#F3F5F7',
  },
  filterPillActive: {
    backgroundColor: '#122F45',
  },
  filterText: { fontSize: 12, fontWeight: '600', color: '#475F70' },
  filterTextActive: { color: '#FFF' },
  rail: { gap: 10 },
  choice: { width: 90, gap: 5 },
  tile: {
    backgroundColor: '#F3F5F6',
    height: 98,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 15,
    borderWidth: 2,
    borderColor: 'transparent',
  },
  thumb: { width: 78, height: 82 },
  chosen: { borderColor: '#144660' },
  check: { position: 'absolute', right: 4, top: 4, padding: 3, borderRadius: 20, backgroundColor: '#144660' },
  itemName: { fontSize: 12, lineHeight: 16, color: '#243F54', textAlign: 'center' },
  emptyBox: {
    backgroundColor: '#F6F8FA',
    borderRadius: 14,
    padding: 14,
    alignItems: 'center',
  },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  chip: {
    backgroundColor: '#E7EFF3',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 16,
    maxWidth: '100%',
  },
  note: { fontSize: 13, color: '#52697B', lineHeight: 18 },
  footer: { paddingHorizontal: 16, paddingVertical: 10, borderTopWidth: 1, borderColor: '#EDF1F4', gap: 8 },
  primary: {
    flexDirection: 'row',
    gap: 10,
    backgroundColor: '#122F45',
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 52,
  },
  disabled: { backgroundColor: '#738597' },
  primaryLabel: { color: '#FFF', fontWeight: '700', fontSize: 16 },
  error: { color: '#9D3623', fontSize: 13, lineHeight: 18 },
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(12, 26, 38, 0.45)',
    justifyContent: 'center',
    paddingHorizontal: 24,
  },
  modalCard: {
    backgroundColor: '#FFF',
    borderRadius: 20,
    padding: 20,
    gap: 12,
  },
  modalTitle: { fontSize: 18, fontWeight: '700', color: '#102A40' },
  modalBody: { fontSize: 14, lineHeight: 20, color: '#475F70' },
  modalActions: { flexDirection: 'row', justifyContent: 'flex-end', gap: 10, marginTop: 6 },
  modalCancel: {
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 12,
    backgroundColor: '#EDF1F4',
  },
  modalCancelText: { fontSize: 14, fontWeight: '600', color: '#334C5E' },
  modalAgree: {
    paddingHorizontal: 18,
    paddingVertical: 10,
    borderRadius: 12,
    backgroundColor: '#122F45',
  },
  modalAgreeText: { fontSize: 14, fontWeight: '600', color: '#FFF' },
});
