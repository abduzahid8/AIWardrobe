import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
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
import * as MediaLibrary from 'expo-media-library';
import { useTranslation } from 'react-i18next';
import { Image as MediaImage } from '../src/components/MediaImage';
import { productImageLoadSource } from '../src/components/ProductImageFallback';
import MannequinCanvas from '../src/components/MannequinCanvas';
import MannequinFitControls from '../src/components/MannequinFitControls';
import { useAppNavigation } from '../hooks/useAppNavigation';
import type { MannequinTryOnInputItem, RootStackParamList } from '../navigation/types';
import {
  isTryOnLimitError,
  mapCategoryToTryOnSlot,
  renderMultiGarmentOutfit,
  tryOnMessage,
} from '../src/services/mannequinService';
import { coerceMaleSpec, manualSpec, outfitPasses, toggleGarment } from '../src/services/mannequinFit';
import { saveMannequin, restoreMannequin, syncProfile } from '../src/services/mannequinProfile';
import { wardrobeMediaReference } from '../src/services/wardrobeMedia';
import type {
  BodySpec3D,
  GarmentTryOnInput,
  TryOnAngle,
  TryOnFitIntent,
  TryOnGarmentSlot,
  TryOnTuckPolicy,
} from '../src/types/mannequin';
import useAuthStore from '../store/auth';
import useBodyProfileStore, { selectActiveProfile } from '../store/bodyProfileStore';
import useWardrobeStore from '../store/wardrobeStore';
import { useSubscriptionGate } from '../src/hooks/useSubscriptionGate';

type Choice = GarmentTryOnInput & { preview: string | number };
type DockSlot = 'layer' | 'top' | 'bottom' | 'shoes';
type SourceTab = 'closet' | 'studio';
type UnverifiedSlotPreview = { slot: DockSlot; preview?: string | number; name?: string };

const DOCK_SLOTS: readonly DockSlot[] = ['layer', 'top', 'bottom', 'shoes'];
const PASS_SEQUENCE: readonly DockSlot[] = ['bottom', 'top', 'layer', 'shoes'];

const DOCK_ICONS: Record<DockSlot, keyof typeof Ionicons.glyphMap> = {
  layer: 'layers-outline',
  top: 'shirt-outline',
  bottom: 'albums-outline',
  shoes: 'footsteps-outline',
};

const SUPABASE_WARDROBE_PATH_RE =
  /\/storage\/v1\/(?:object|render\/image)\/(?:authenticated|public|sign)\/wardrobe-images\//i;

const DATA_IMAGE_RE = /^data:image\/(?:jpeg|png|webp);base64,.+/i;

const OUTERWEAR_HINT_RE =
  /\b(jacket|coat|blazer|cardigan|hoodie|trench|parka|overcoat|vest|gilet|outerwear|overshirt|shacket|bomber|blouson|windbreaker|anorak|peacoat|chore|puffer|raincoat|harrington|mac|field|sport\s+coat|suit\s+jacket|zip[- ]?up)\b/i;

const BOTTOM_HINT_RE =
  /\b(pants|trousers?|jeans|chinos?|skirt|shorts|leggings|denim|joggers|cargo|slacks|sweatpants|bermuda)\b/i;

const SHOE_HINT_RE =
  /\b(shoes?|footwear|sneakers?|loafers?|boots?|heels?|sandals?|derby|derbies|oxfords?|brogues?|monk|trainers?|moccasins?|espadrilles?|chelsea|chukka|boat\s+shoes?)\b/i;

function normalizeGarmentPreviewUri(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return '';
  return trimmed.replace(/(\.(?:jpe?g|png|webp|avif|gif))&(?=[^&=]+=)/i, '$1?');
}

function isPublicHttpsGarmentUrl(raw: string): boolean {
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:') return false;
  if (parsed.username || parsed.password) return false;
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (!host) return false;
  if (
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host.endsWith('.internal')
  ) {
    return false;
  }
  if (/^\d{1,3}(?:\.\d{1,3}){3}$/.test(host)) return false;
  if (host.includes(':')) return false;
  return true;
}

function isSupportedGarmentUri(uri: string): boolean {
  if (!uri) return false;
  if (uri.startsWith('file://')) return true;
  if (DATA_IMAGE_RE.test(uri)) return true;
  if (wardrobeMediaReference(uri) || SUPABASE_WARDROBE_PATH_RE.test(uri)) return true;
  return isPublicHttpsGarmentUrl(uri);
}

function sanitizeGarmentId(rawId: unknown, slot: TryOnGarmentSlot, index: number): string {
  const fallback = `item-${slot}-${index}`;
  if (rawId === undefined || rawId === null) return fallback;
  const cleaned = String(rawId)
    .trim()
    .replace(/[^a-zA-Z0-9._-]/g, '-')
    .slice(0, 128);
  return /^[a-zA-Z0-9._-]{1,128}$/.test(cleaned) ? cleaned : fallback;
}

function buildRenderKey(
  userId: string | undefined,
  bucketId: string,
  fitIntent: TryOnFitIntent,
  tuckPolicy: TryOnTuckPolicy,
  items: Choice[]
): string {
  return JSON.stringify([
    userId,
    bucketId,
    fitIntent,
    tuckPolicy,
    items.map((g) => [g.id, g.slot, g.source, g.imageUri]),
  ]);
}

function basic(id: string, name: string, slot: DockSlot, preview: number): Choice {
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
  basic('basic_navy_jacket', 'Navy jacket', 'layer', require('../assets/images/basic_navy_jacket.png')),
  basic('basic_cardigan', 'Cardigan', 'layer', require('../assets/images/basic_cardigan.png')),
  basic('basic_zip_hoodie', 'Zip hoodie', 'layer', require('../assets/images/basic_zip_hoodie.png')),
  basic('basic_white_tshirt', 'White tee', 'top', require('../assets/images/basic_white_tshirt.png')),
  basic('basic_polo_navy', 'Navy polo', 'top', require('../assets/images/basic_polo_navy.png')),
  basic('basic_polo_brown', 'Brown polo', 'top', require('../assets/images/basic_polo_brown.png')),
  basic('basic_polo_argyle', 'Argyle polo', 'top', require('../assets/images/basic_polo_argyle.png')),
  basic('basic_sweater', 'Sweater', 'top', require('../assets/images/basic_sweater.png')),
  basic('basic_brown_pants', 'Brown trousers', 'bottom', require('../assets/images/basic_brown_pants.png')),
  basic('basic_white_trousers', 'Ivory trousers', 'bottom', require('../assets/images/basic_white_trousers.png')),
  basic('basic_brown_loafers', 'Brown loafers', 'shoes', require('../assets/images/basic_brown_loafers.png')),
  basic('basic_grey_loafers', 'Grey loafers', 'shoes', require('../assets/images/basic_grey_loafers.png')),
  basic('basic_white_sneakers', 'White sneakers', 'shoes', require('../assets/images/basic_white_sneakers.png')),
];

const DEFAULT_STUDIO_KIT_IDS: Record<DockSlot, string> = {
  layer: 'basic_navy_jacket',
  top: 'basic_white_tshirt',
  bottom: 'basic_brown_pants',
  shoes: 'basic_brown_loafers',
};

function defaultBasicForSlot(slot: DockSlot): Choice | undefined {
  return STUDIO_SAMPLES.find((s) => s.id === DEFAULT_STUDIO_KIT_IDS[slot]);
}

function withDefaultComplements(
  verified: Choice[],
  hasRouteItems: boolean,
  hasUnverified: boolean
): Choice[] {
  const passes = outfitPasses(verified);
  if (hasRouteItems || hasUnverified) return passes;
  if (passes.some((p) => p.slot === 'dress')) return passes;
  if (passes.length > 0) return passes;

  const next: Choice[] = [];
  for (const slot of DOCK_SLOTS) {
    const fallback = defaultBasicForSlot(slot);
    if (fallback) next.push(fallback);
  }
  return outfitPasses(next);
}

function resolveInitialItemImage(item: MannequinTryOnInputItem): string | number | undefined {
  const candidates = [item.imageUrl, item.thumbnailUrl, item.image];
  for (const cand of candidates) {
    if (typeof cand === 'number') return cand;
    if (typeof cand === 'string') {
      const normalized = normalizeGarmentPreviewUri(cand);
      if (normalized.length > 0) return normalized;
    }
  }
  return undefined;
}

function resolveSlotForInputItem(item: MannequinTryOnInputItem): TryOnGarmentSlot {
  if (item.slot) return item.slot;
  const candidateFields = [item.macroCategory, item.category, item.type, item.garmentType, item.subCategory];
  const combinedName = `${item.subCategory || ''} ${item.name || ''}`.toLowerCase();

  for (const rawField of candidateFields) {
    const token = typeof rawField === 'string' ? rawField.trim().toLowerCase() : '';
    if (!token || token === 'other') continue;
    if (
      /^(shoes?|footwear|sneakers?|loafers?|boots?|heels?|sandals?|derby|derbies|oxfords?|brogues?|monk|trainers?|moccasins?|espadrilles?|chelsea|chukka|boat\s+shoes?)$/.test(
        token
      )
    ) {
      if (/^oxfords?$/.test(token) && /\boxford\b.*\b(shirt|button|collar|polo)\b/.test(combinedName)) {
        return 'top';
      }
      return 'shoes';
    }
    if (/^(dress|dresses|gown|jumpsuit|romper)$/.test(token)) return 'dress';
    if (
      /^(outerwear|layer|jacket|coat|blazer|cardigan|hoodie|trench|parka|overcoat|vest|gilet|overshirt|shacket|bomber|blouson|windbreaker|anorak|peacoat|chore|puffer|raincoat|harrington|mac|field|sport\s+coat|suit\s+jacket|zip[- ]?up)$/.test(
        token
      )
    ) {
      return 'layer';
    }
    if (
      /^(bottom|bottoms|lower_body|pants|trousers?|jeans|chinos?|skirt|shorts|leggings|denim|joggers|cargo|slacks|sweatpants|bermuda)$/.test(
        token
      )
    ) {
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
      return OUTERWEAR_HINT_RE.test(combinedName) ? 'layer' : 'top';
    }
  }

  if (/\boxford\b.*\b(shirt|button|collar|polo)\b/.test(combinedName)) {
    return 'top';
  }
  if (OUTERWEAR_HINT_RE.test(combinedName)) {
    return 'layer';
  }
  if (SHOE_HINT_RE.test(combinedName)) {
    return 'shoes';
  }
  if (BOTTOM_HINT_RE.test(combinedName)) {
    return 'bottom';
  }
  return mapCategoryToTryOnSlot(
    item.category || item.garmentType || item.type || item.macroCategory,
    item.subCategory || item.macroCategory,
    item.name
  );
}

function toVerifiedChoice(
  item: MannequinTryOnInputItem,
  source?: 'user' | 'catalog',
  index = 0
): {
  choice?: Choice;
  unverified?: UnverifiedSlotPreview;
} {
  const slot = resolveSlotForInputItem(item);
  if (slot === 'accessory') return {};
  const preview = resolveInitialItemImage(item);
  if (typeof preview === 'number') {
    const sample = STUDIO_SAMPLES.find((g) => g.preview === preview);
    return sample ? { choice: sample } : {};
  }
  if (!preview) return {};
  if (preview.startsWith('asset://basic_')) {
    const sample = STUDIO_SAMPLES.find((g) => g.imageUri === preview);
    return sample ? { choice: sample } : {};
  }
  if (isSupportedGarmentUri(preview)) {
    return {
      choice: {
        id: sanitizeGarmentId(item.id, slot, index),
        name: item.name || item.subCategory || slot,
        slot,
        imageUri: preview,
        preview,
        source: source === 'catalog' ? 'user' : source || 'user',
        garmentPhotoType: 'auto',
      },
    };
  }
  if (slot === 'layer' || slot === 'top' || slot === 'bottom' || slot === 'shoes') {
    return { unverified: { slot, preview, name: item.name } };
  }
  return {};
}

function pushVerifiedChoiceWithCollisionCheck(verified: Choice[], choice: Choice): void {
  if (choice.slot === 'top') {
    const existingTop = verified.find((c) => c.slot === 'top');
    const hasLayer = verified.some((c) => c.slot === 'layer');
    if (existingTop && !hasLayer) {
      if (OUTERWEAR_HINT_RE.test(existingTop.name || '') && !OUTERWEAR_HINT_RE.test(choice.name || '')) {
        existingTop.slot = 'layer';
      } else {
        choice.slot = 'layer';
      }
    }
  }
  verified.push(choice);
}

function parseRouteItems(params: RootStackParamList['MannequinTryOn']) {
  const verified: Choice[] = [];
  const unverifiedBySlot: Partial<Record<DockSlot, UnverifiedSlotPreview>> = {};

  (params?.initialGarments ?? []).forEach((g, idx) => {
    const basicSample = STUDIO_SAMPLES.find((s) => s.imageUri === g.imageUri);
    if (basicSample) {
      pushVerifiedChoiceWithCollisionCheck(verified, { ...basicSample });
      return;
    }
    const res = toVerifiedChoice({ ...g, imageUrl: g.imageUri }, g.source, idx);
    if (res.choice) pushVerifiedChoiceWithCollisionCheck(verified, res.choice);
    if (res.unverified) unverifiedBySlot[res.unverified.slot] = res.unverified;
  });

  (params?.initialItems ?? []).forEach((item, idx) => {
    const res = toVerifiedChoice(item, undefined, idx);
    if (res.choice) pushVerifiedChoiceWithCollisionCheck(verified, res.choice);
    if (res.unverified) unverifiedBySlot[res.unverified.slot] = res.unverified;
  });

  return {
    verified,
    unverifiedBySlot,
    hasRouteItems: (params?.initialItems?.length ?? 0) + (params?.initialGarments?.length ?? 0) > 0,
  };
}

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
  const spec = coerceMaleSpec(profile?.mannequinSpec) ?? defaults;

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

  const initialPieces = useMemo(
    () =>
      withDefaultComplements(
        routeParsed.verified,
        routeParsed.hasRouteItems,
        Object.keys(routeParsed.unverifiedBySlot).length > 0
      ),
    [routeParsed]
  );
  const routeKey = useMemo(
    () =>
      JSON.stringify(
        routeParsed.verified.map((g) => [g.id, g.slot, g.source, g.imageUri])
      ),
    [routeParsed.verified]
  );

  const [unverifiedBySlot, setUnverifiedBySlot] = useState<Partial<Record<DockSlot, UnverifiedSlotPreview>>>(
    () => routeParsed.unverifiedBySlot
  );
  const [pieces, setPieces] = useState<Choice[]>(() => initialPieces);
  const [pickerSlot, setPickerSlot] = useState<DockSlot | null>(null);
  const [fitModalVisible, setFitModalVisible] = useState(false);
  const [sourceTab, setSourceTab] = useState<SourceTab>(() =>
    closetChoices.length > 0 ? 'closet' : 'studio'
  );
  const [isBusy, setIsBusy] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [error, setError] = useState('');
  const [saveNotice, setSaveNotice] = useState('');
  const [fitIntent, setFitIntent] = useState<TryOnFitIntent>('auto');
  const [tuckPolicy, setTuckPolicy] = useState<TryOnTuckPolicy>('auto');
  const [activeAngle, setActiveAngle] = useState<TryOnAngle>('front');
  const [loadingAngle, setLoadingAngle] = useState<TryOnAngle | null>(null);
  const [render, setRender] = useState<{ key: string; resultsByAngle: Partial<Record<TryOnAngle, string>> }>();
  const [savedUrl, setSavedUrl] = useState('');
  const [isSavingLook, setIsSavingLook] = useState(false);
  const [isSharingLook, setIsSharingLook] = useState(false);
  const [consentOpen, setConsentOpen] = useState(false);

  const inProgress = useRef(false);
  const angleInProgress = useRef(false);
  const autoDrapedKeyRef = useRef<string | null>(null);
  const latestEdit = useRef(0);
  const latestKeyRef = useRef('');
  const consentResolver = useRef<((accepted: boolean) => void) | null>(null);
  const cachedShareFile = useRef<{ url: string; localUri: string } | null>(null);

  useEffect(() => {
    setUnverifiedBySlot(routeParsed.unverifiedBySlot);
    setPieces(initialPieces);
    setRender(undefined);
    setActiveAngle('front');
    setLoadingAngle(null);
    setError('');
    autoDrapedKeyRef.current = null;
  }, [routeParsed, initialPieces, userId]);

  useEffect(() => {
    if (closetChoices.length > 0 && routeParsed.verified.every((v) => v.source === 'user')) {
      setSourceTab('closet');
    } else if (closetChoices.length === 0) {
      setSourceTab('studio');
    }
  }, [closetChoices.length, routeParsed.verified]);

  useEffect(() => {
    if (userId && !coerceMaleSpec(profile?.mannequinSpec)) {
      void restoreMannequin(userId).catch(() => undefined);
    }
  }, [userId, profile?.mannequinSpec]);

  useEffect(() => {
    if (!isBusy) {
      setElapsedSeconds(0);
      return;
    }
    const timer = setInterval(() => {
      setElapsedSeconds((sec) => sec + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [isBusy]);

  const activePassSlot = useMemo<DockSlot | null>(() => {
    if (!isBusy) return null;
    const filledOrder = PASS_SEQUENCE.filter((slot) => pieces.some((p) => p.slot === slot));
    if (!filledOrder.length) return null;
    const idx = Math.min(filledOrder.length - 1, Math.floor(elapsedSeconds / 3));
    return filledOrder[idx] ?? null;
  }, [isBusy, pieces, elapsedSeconds]);

  const completedPassSlots = useMemo(() => {
    if (!isBusy) return new Set<DockSlot>();
    const filledOrder = PASS_SEQUENCE.filter((slot) => pieces.some((p) => p.slot === slot));
    const idx = Math.min(filledOrder.length - 1, Math.floor(elapsedSeconds / 3));
    return new Set(filledOrder.slice(0, idx));
  }, [isBusy, pieces, elapsedSeconds]);

  const apply = useCallback(
    (next: BodySpec3D) => {
      if (!userId || useAuthStore.getState().user?.id !== userId) return;
      setError('');
      setRender(undefined);
      setActiveAngle('front');
      setLoadingAngle(null);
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

  const ensureTryOnConsent = useCallback(async (): Promise<boolean> => {
    if (!userId) return false;
    const storageKey = `tryon_consent_v1_${userId}`;
    try {
      const stored = await AsyncStorage.getItem(storageKey);
      if (stored === 'true') return true;
    } catch {
      // Proceed to explicit prompt if storage read fails.
    }
    const accepted = await new Promise<boolean>((resolve) => {
      consentResolver.current = resolve;
      setConsentOpen(true);
    });
    if (accepted) {
      try {
        await AsyncStorage.setItem(storageKey, 'true');
      } catch {
        // Non-fatal; user explicitly consented for this session.
      }
    }
    return accepted;
  }, [userId]);

  const resolveConsent = useCallback((accepted: boolean) => {
    setConsentOpen(false);
    consentResolver.current?.(accepted);
    consentResolver.current = null;
  }, []);

  const key = buildRenderKey(userId, spec.mannequinBucketId, fitIntent, tuckPolicy, pieces);
  latestKeyRef.current = key;
  const resultsByAngle = render?.key === key ? render.resultsByAngle : undefined;
  const currentResultUrl = resultsByAngle?.[activeAngle] ?? resultsByAngle?.front ?? '';

  const drape = useCallback(
    async (overridePieces?: Choice[]) => {
      const targetPieces = overridePieces ?? pieces;
      if (inProgress.current || !targetPieces.length || !requireFeature('tryOns')) return;
      const requestKey = buildRenderKey(userId, spec.mannequinBucketId, fitIntent, tuckPolicy, targetPieces);
      inProgress.current = true;
      try {
        const allowed = await ensureTryOnConsent();
        if (!allowed || useAuthStore.getState().user?.id !== userId) return;
        autoDrapedKeyRef.current = routeKey;
        setIsBusy(true);
        setError('');
        const data = await renderMultiGarmentOutfit({
          mannequinSpec: spec,
          photoProcessingConsent: true,
          garments: targetPieces,
          angle: 'front',
          fitIntent,
          tuckPolicy,
        });
        setRender({ key: requestKey, resultsByAngle: { front: data.resultUrl } });
        setActiveAngle('front');
        setSavedUrl('');
        void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success).catch(() => undefined);
      } catch (e) {
        if (isTryOnLimitError(e)) {
          setError('');
          nav.navigate('Paywall', { triggerFeature: 'tryOns', reason: 'quota_reached' });
          return;
        }
        setError(tryOnMessage(e, t));
      } finally {
        inProgress.current = false;
        setIsBusy(false);
      }
    },
    [pieces, requireFeature, ensureTryOnConsent, userId, spec, fitIntent, tuckPolicy, t, nav]
  );

  const handleSelectAngle = useCallback(
    async (nextAngle: TryOnAngle) => {
      if (!resultsByAngle?.front || resultsByAngle[nextAngle]) {
        setActiveAngle(nextAngle);
        return;
      }
      if (inProgress.current || angleInProgress.current || !pieces.length) return;
      angleInProgress.current = true;
      const requestKey = key;
      setLoadingAngle(nextAngle);
      setError('');
      try {
        const data = await renderMultiGarmentOutfit({
          mannequinSpec: spec,
          photoProcessingConsent: true,
          garments: pieces,
          angle: nextAngle,
          fitIntent,
          tuckPolicy,
        });
        if (useAuthStore.getState().user?.id !== userId || latestKeyRef.current !== requestKey) return;
        setRender((prev) =>
          prev?.key === requestKey
            ? { key: requestKey, resultsByAngle: { ...prev.resultsByAngle, [nextAngle]: data.resultUrl } }
            : prev
        );
        setActiveAngle(nextAngle);
      } catch (e) {
        if (isTryOnLimitError(e)) {
          setError('');
          nav.navigate('Paywall', { triggerFeature: 'tryOns', reason: 'quota_reached' });
          return;
        }
        setError(tryOnMessage(e, t));
      } finally {
        angleInProgress.current = false;
        setLoadingAngle(null);
      }
    },
    [resultsByAngle, pieces, key, spec, fitIntent, tuckPolicy, userId, t, nav]
  );

  // Auto-drape on mount when opened with a multi-item look containing >= 1 runnable item and prior consent
  useEffect(() => {
    if (
      autoDrapedKeyRef.current === routeKey ||
      !routeParsed.hasRouteItems ||
      initialPieces.length === 0 ||
      !userId
    ) {
      return;
    }
    let cancelled = false;
    void AsyncStorage.getItem(`tryon_consent_v1_${userId}`)
      .then((stored) => {
        if (
          !cancelled &&
          stored === 'true' &&
          autoDrapedKeyRef.current !== routeKey &&
          !inProgress.current
        ) {
          autoDrapedKeyRef.current = routeKey;
          void drape(initialPieces);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [routeKey, routeParsed.hasRouteItems, initialPieces, userId, drape]);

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
    const url = currentResultUrl;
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
  }, [currentResultUrl, isSavingLook, downloadResultToCache, t]);

  const handleShareLook = useCallback(async () => {
    const url = currentResultUrl;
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
  }, [currentResultUrl, isSharingLook, downloadResultToCache, t]);

  const changePieces = useCallback((next: Choice[]) => {
    setPieces(next);
    setRender(undefined);
    setActiveAngle('front');
    setLoadingAngle(null);
    setError('');
  }, []);

  const handleMatchUnverified = useCallback(() => {
    const next = [...pieces];
    const remainingUnverified: Partial<Record<DockSlot, UnverifiedSlotPreview>> = {};
    for (const slot of DOCK_SLOTS) {
      if (!unverifiedBySlot[slot]) continue;
      if (next.some((p) => p.slot === slot)) continue;
      const closetMatch = closetChoices.find((c) => c.slot === slot);
      const studioMatch = defaultBasicForSlot(slot);
      const match = closetMatch ?? studioMatch;
      if (match) {
        next.push(match);
      } else {
        remainingUnverified[slot] = unverifiedBySlot[slot];
      }
    }
    setUnverifiedBySlot(remainingUnverified);
    changePieces(outfitPasses(next));
  }, [pieces, unverifiedBySlot, closetChoices, changePieces]);

  const pickerChoices = useMemo(() => {
    if (!pickerSlot) return [];
    const base = sourceTab === 'closet' ? closetChoices : localizedSamples;
    return base.filter((item) => item.slot === pickerSlot);
  }, [pickerSlot, sourceTab, closetChoices, localizedSamples]);

  const hasUnverifiedSlots = useMemo(
    () => DOCK_SLOTS.some((slot) => !!unverifiedBySlot[slot] && !pieces.some((p) => p.slot === slot)),
    [unverifiedBySlot, pieces]
  );

  // Zero-scroll hero geometry targeting ~62-66% viewport height on 393x852
  const stageWidth = Math.max(280, width - 24);
  const stageHeight = Math.round(Math.min(height * 0.63, Math.max(360, height - 292)));

  return (
    <SafeAreaView style={s.root}>
      {/* Top Bar (44pt) */}
      <View style={s.header}>
        <Pressable
          testID="mannequinBackBtn"
          accessibilityLabel={t('mannequinTryOn.back')}
          accessibilityRole="button"
          style={s.iconBtn}
          onPress={() => (nav.canGoBack() ? nav.goBack() : nav.navigate('BodyProfile'))}
        >
          <Ionicons name="chevron-back" size={22} color="#102A40" />
        </Pressable>

        <Text style={s.title} numberOfLines={1}>
          {t('mannequinTryOn.screenTitle')}
        </Text>

        <Pressable
          testID="mannequinFitBtn"
          accessibilityLabel={t('mannequinTryOn.tabs.fit')}
          accessibilityRole="button"
          style={s.iconBtn}
          onPress={() => setFitModalVisible(true)}
        >
          <Ionicons name="options-outline" size={20} color="#102A40" />
          {(fitIntent !== 'auto' || tuckPolicy !== 'auto') && (
            <View testID="fitActiveDot" style={s.fitActiveDot} />
          )}
        </Pressable>
      </View>

      {/* Main Zero-Scroll Atelier Body */}
      <View style={s.main}>
        <MannequinCanvas
          testID="mannequin-tryon-canvas"
          mannequinSpec={spec}
          compositeUri={resultsByAngle?.front}
          resultsByAngle={resultsByAngle}
          activeAngle={activeAngle}
          loadingAngle={loadingAngle}
          onSelectAngle={(next) => void handleSelectAngle(next)}
          width={stageWidth}
          height={stageHeight}
          prefetchFit={fitModalVisible}
          isBusy={isBusy}
          elapsedSeconds={elapsedSeconds}
          isSaving={isSavingLook}
          isSaved={!!currentResultUrl && savedUrl === currentResultUrl}
          isSharing={isSharingLook}
          onSaveLook={() => void handleSaveLook()}
          onShareLook={() => void handleShareLook()}
        />

        {/* Compact 1-tap Match pill when unverified third-party shop items are present */}
        {hasUnverifiedSlots && (
          <View style={s.matchRow}>
            <Pressable
              testID="matchUnverifiedBtn"
              accessibilityRole="button"
              style={s.matchPill}
              onPress={handleMatchUnverified}
            >
              <Ionicons name="sparkles-outline" size={14} color="#122F45" />
              <Text style={s.matchPillText}>{t('mannequinTryOn.matchAction')}</Text>
            </Pressable>
          </View>
        )}

        {/* 4-Slot Visual Outfit Dock (84pt) */}
        <View style={s.dock} testID="outfitDock">
          {DOCK_SLOTS.map((slot) => {
            const item = pieces.find((p) => p.slot === slot);
            const unverified = !item ? unverifiedBySlot[slot] : undefined;
            const isSlotActive = isBusy && activePassSlot === slot;
            const isSlotDone = isBusy && completedPassSlots.has(slot);
            const isSlotDimmed = isBusy && !isSlotActive && !isSlotDone;

            return (
              <Pressable
                key={slot}
                testID={`outfitSlot-${slot}`}
                accessibilityRole="button"
                disabled={isBusy}
                onPress={() => {
                  setSourceTab(item?.source === 'user' || (!item && closetChoices.length > 0) ? 'closet' : 'studio');
                  setPickerSlot(slot);
                }}
                style={[
                  s.dockTile,
                  item && s.dockTileFilled,
                  isSlotActive && s.dockTilePulse,
                  isSlotDimmed && s.dockTileDimmed,
                ]}
              >
                {item ? (
                  <>
                    <MediaImage
                      style={s.dockThumb}
                      source={typeof item.preview === 'string' ? productImageLoadSource(item.preview) : item.preview}
                      resizeMode="contain"
                    />
                    {!isBusy && (
                      <Pressable
                        testID={`clearSlot-${slot}`}
                        hitSlop={8}
                        style={s.dockClear}
                        onPress={(e) => {
                          e?.stopPropagation?.();
                          changePieces(pieces.filter((p) => p.id !== item.id));
                        }}
                      >
                        <Ionicons name="close" size={11} color="#FFFFFF" />
                      </Pressable>
                    )}
                    {isSlotDone && (
                      <View style={s.dockDoneBadge}>
                        <Ionicons name="checkmark" size={11} color="#FFFFFF" />
                      </View>
                    )}
                  </>
                ) : unverified ? (
                  <>
                    {unverified.preview ? (
                      <MediaImage
                        style={[s.dockThumb, s.dockThumbDimmed]}
                        source={
                          typeof unverified.preview === 'string'
                            ? productImageLoadSource(unverified.preview)
                            : unverified.preview
                        }
                        resizeMode="contain"
                      />
                    ) : (
                      <Ionicons name={DOCK_ICONS[slot]} size={22} color="#8A9BA8" />
                    )}
                    <View style={s.swapBadge}>
                      <Text style={s.swapBadgeText}>{t('mannequinTryOn.swapBadge')}</Text>
                    </View>
                  </>
                ) : (
                  <>
                    <Ionicons name={DOCK_ICONS[slot]} size={22} color="#8A9BA8" />
                    <Text style={s.dockEmptyLabel} numberOfLines={1}>
                      {t(`mannequinTryOn.slots.${slot}`)}
                    </Text>
                  </>
                )}
              </Pressable>
            );
          })}
        </View>
      </View>

      {/* Primary CTA */}
      <View style={s.footer}>
        {!!error && (
          <Text accessibilityRole="alert" style={s.error} testID="mannequinRenderError">
            {error}
          </Text>
        )}
        <Pressable
          testID="mannequinRenderCompositeBtn"
          accessibilityRole="button"
          disabled={isBusy || !pieces.length}
          style={[s.primary, !isBusy && !pieces.length && s.disabled]}
          onPress={() => void drape()}
        >
          {isBusy ? (
            <ActivityIndicator color="#FFFFFF" />
          ) : (
            <Text style={s.primaryLabel}>{t('mannequinTryOn.drapeOutfit')}</Text>
          )}
        </Pressable>
      </View>

      {/* Slot Picker Bottom Sheet (58% height) */}
      <Modal
        visible={pickerSlot !== null}
        transparent
        animationType="slide"
        onRequestClose={() => setPickerSlot(null)}
      >
        <View style={s.sheetBackdrop}>
          <Pressable style={StyleSheet.absoluteFill} onPress={() => setPickerSlot(null)} />
          <View style={[s.sheetCard, { height: Math.round(height * 0.58) }]} testID="slotPickerModal">
            <View style={s.sheetHeader}>
              <Text style={s.sheetTitle}>
                {pickerSlot ? t(`mannequinTryOn.slots.${pickerSlot}`) : ''}
              </Text>
              <Pressable
                testID="closeSlotPickerBtn"
                style={s.sheetClose}
                onPress={() => setPickerSlot(null)}
              >
                <Ionicons name="close" size={20} color="#102A40" />
              </Pressable>
            </View>

            <View style={s.segment}>
              {(['closet', 'studio'] as const).map((src) => (
                <Pressable
                  key={src}
                  testID={src === 'closet' ? 'sourceClosetTab' : 'sourceStudioTab'}
                  accessibilityRole="button"
                  accessibilityState={{ selected: sourceTab === src }}
                  style={[s.segBtn, sourceTab === src && s.segBtnActive]}
                  onPress={() => setSourceTab(src)}
                >
                  <Text style={[s.segText, sourceTab === src && s.segTextActive]}>
                    {t(`mannequinTryOn.sources.${src}`)}
                  </Text>
                </Pressable>
              ))}
            </View>

            {pickerChoices.length > 0 ? (
              <ScrollView contentContainerStyle={s.grid} showsVerticalScrollIndicator={false}>
                {pickerChoices.map((item) => {
                  const selected = pieces.some((p) => p.id === item.id);
                  return (
                    <Pressable
                      key={item.id}
                      testID={'mannequinPickGarment-' + item.id}
                      accessibilityRole="button"
                      accessibilityState={{ selected }}
                      style={[s.gridTile, selected && s.gridTileSelected]}
                      onPress={() => {
                        changePieces(toggleGarment(pieces, item));
                        if (pickerSlot) {
                          setUnverifiedBySlot((prev) => {
                            const copy = { ...prev };
                            delete copy[pickerSlot];
                            return copy;
                          });
                        }
                        setPickerSlot(null);
                      }}
                    >
                      <MediaImage
                        style={s.gridThumb}
                        source={typeof item.preview === 'string' ? productImageLoadSource(item.preview) : item.preview}
                        resizeMode="contain"
                      />
                      {selected && (
                        <View style={s.gridCheck}>
                          <Ionicons name="checkmark" size={13} color="#FFFFFF" />
                        </View>
                      )}
                    </Pressable>
                  );
                })}
              </ScrollView>
            ) : (
              <View style={s.emptyBox}>
                <Text style={s.emptyText}>{t('mannequinTryOn.emptyCloset')}</Text>
              </View>
            )}
          </View>
        </View>
      </Modal>

      {/* Proportions Modal (Male-only sliders) */}
      <Modal
        visible={fitModalVisible}
        transparent
        animationType="slide"
        onRequestClose={() => setFitModalVisible(false)}
      >
        <View style={s.sheetBackdrop}>
          <Pressable style={StyleSheet.absoluteFill} onPress={() => setFitModalVisible(false)} />
          <View style={[s.fitSheetCard, { maxHeight: Math.round(height * 0.72) }]} testID="fitModal">
            <View style={s.sheetHeader}>
              <Text style={s.sheetTitle}>{t('mannequinTryOn.tabs.fit')}</Text>
              <Pressable
                testID="closeFitModalBtn"
                style={s.sheetClose}
                onPress={() => setFitModalVisible(false)}
              >
                <Ionicons name="close" size={20} color="#102A40" />
              </Pressable>
            </View>
            <ScrollView showsVerticalScrollIndicator={false} contentContainerStyle={s.fitSheetScroll}>
              <MannequinFitControls
                spec={spec}
                onChange={apply}
                fitIntent={fitIntent}
                onChangeFitIntent={(next) => {
                  setFitIntent(next);
                  setRender(undefined);
                  setActiveAngle('front');
                  setLoadingAngle(null);
                  setError('');
                }}
                tuckPolicy={tuckPolicy}
                onChangeTuckPolicy={(next) => {
                  setTuckPolicy(next);
                  setRender(undefined);
                  setActiveAngle('front');
                  setLoadingAngle(null);
                  setError('');
                }}
              />
              {!!saveNotice && (
                <Pressable
                  onPress={() => {
                    setFitModalVisible(false);
                    nav.navigate('BodyProfile');
                  }}
                >
                  <Text style={s.saveNoticeLink}>{saveNotice}</Text>
                </Pressable>
              )}
            </ScrollView>
          </View>
        </View>
      </Modal>

      {/* One-time Studio Try-On Consent Modal */}
      <Modal
        visible={consentOpen}
        transparent
        animationType="fade"
        onRequestClose={() => resolveConsent(false)}
      >
        <View style={s.modalBackdrop}>
          <View style={s.modalCard} testID="tryOnConsentModal">
            <Text style={s.modalTitle}>{t('mannequinTryOn.consent.studioTitle')}</Text>
            <Text style={s.modalBody}>{t('mannequinTryOn.consent.studioBody')}</Text>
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
  root: { flex: 1, backgroundColor: '#FFFFFF' },
  header: {
    height: 44,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 16,
  },
  title: { color: '#102A40', fontWeight: '700', fontSize: 18, letterSpacing: -0.3 },
  iconBtn: {
    height: 40,
    width: 40,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#F2F5F7',
    position: 'relative',
  },
  fitActiveDot: {
    position: 'absolute',
    top: 6,
    right: 6,
    width: 7,
    height: 7,
    borderRadius: 3.5,
    backgroundColor: '#122F45',
  },
  main: {
    flex: 1,
    justifyContent: 'space-between',
    paddingTop: 6,
    paddingBottom: 10,
  },
  matchRow: {
    alignItems: 'center',
    paddingTop: 4,
  },
  matchPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#EDF2F6',
    borderWidth: 1,
    borderColor: '#D0DCE5',
    borderRadius: 999,
    paddingHorizontal: 14,
    paddingVertical: 6,
  },
  matchPillText: {
    fontSize: 12,
    fontWeight: '700',
    color: '#122F45',
  },
  dock: {
    height: 84,
    flexDirection: 'row',
    paddingHorizontal: 16,
    gap: 8,
  },
  dockTile: {
    flex: 1,
    height: 82,
    borderRadius: 16,
    backgroundColor: '#F7F9FA',
    borderWidth: 1,
    borderColor: '#DCE4EA',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 4,
    position: 'relative',
  },
  dockTileFilled: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: 'rgba(16, 42, 64, 0.11)',
    shadowColor: '#0F2537',
    shadowOpacity: 0.05,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 2 },
    elevation: 2,
  },
  dockTilePulse: {
    borderWidth: 2,
    borderColor: '#122F45',
    transform: [{ scale: 1.03 }],
  },
  dockTileDimmed: {
    opacity: 0.45,
  },
  dockThumb: {
    width: 52,
    height: 52,
  },
  dockThumbDimmed: {
    opacity: 0.4,
  },
  dockEmptyLabel: {
    fontSize: 11,
    fontWeight: '600',
    color: '#6D7E8E',
  },
  dockClear: {
    position: 'absolute',
    top: 4,
    right: 4,
    width: 18,
    height: 18,
    borderRadius: 9,
    backgroundColor: 'rgba(16, 42, 64, 0.62)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  dockDoneBadge: {
    position: 'absolute',
    top: 4,
    right: 4,
    width: 18,
    height: 18,
    borderRadius: 9,
    backgroundColor: '#156A43',
    alignItems: 'center',
    justifyContent: 'center',
  },
  swapBadge: {
    position: 'absolute',
    bottom: 6,
    backgroundColor: '#122F45',
    borderRadius: 999,
    paddingHorizontal: 7,
    paddingVertical: 2,
  },
  swapBadgeText: {
    color: '#FFFFFF',
    fontSize: 10,
    fontWeight: '700',
  },
  footer: {
    paddingHorizontal: 16,
    paddingBottom: 8,
    gap: 6,
  },
  error: {
    color: '#B42318',
    fontSize: 12,
    fontWeight: '600',
    textAlign: 'center',
  },
  primary: {
    height: 52,
    borderRadius: 18,
    backgroundColor: '#122F45',
    shadowColor: '#102A40',
    shadowOpacity: 0.16,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 4 },
    elevation: 3,
    alignItems: 'center',
    justifyContent: 'center',
  },
  disabled: {
    opacity: 0.45,
  },
  primaryLabel: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '700',
  },
  sheetBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(16, 42, 64, 0.35)',
    justifyContent: 'flex-end',
  },
  sheetCard: {
    backgroundColor: '#FFFFFF',
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    paddingHorizontal: 16,
    paddingTop: 16,
    paddingBottom: 24,
    gap: 12,
  },
  fitSheetCard: {
    backgroundColor: '#FFFFFF',
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    paddingHorizontal: 20,
    paddingTop: 16,
    paddingBottom: 24,
    gap: 16,
  },
  fitSheetScroll: {
    gap: 16,
    paddingBottom: 8,
  },
  sheetHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  sheetTitle: {
    fontSize: 17,
    fontWeight: '700',
    color: '#102A40',
  },
  sheetClose: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: '#F2F5F7',
    alignItems: 'center',
    justifyContent: 'center',
  },
  segment: {
    flexDirection: 'row',
    backgroundColor: '#EEF2F5',
    borderRadius: 999,
    padding: 3,
    alignSelf: 'flex-start',
  },
  segBtn: {
    paddingHorizontal: 16,
    paddingVertical: 7,
    borderRadius: 999,
  },
  segBtnActive: {
    backgroundColor: '#122F45',
  },
  segText: {
    fontSize: 13,
    fontWeight: '600',
    color: '#475F70',
  },
  segTextActive: {
    color: '#FFFFFF',
  },
  grid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
    paddingBottom: 16,
  },
  gridTile: {
    width: '31%',
    aspectRatio: 0.9,
    borderRadius: 16,
    backgroundColor: '#F7F9FA',
    borderWidth: 1,
    borderColor: '#E1E7EC',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 8,
    position: 'relative',
  },
  gridTileSelected: {
    borderWidth: 2,
    borderColor: '#122F45',
    backgroundColor: '#FFFFFF',
  },
  gridThumb: {
    width: '100%',
    height: '100%',
  },
  gridCheck: {
    position: 'absolute',
    top: 6,
    right: 6,
    width: 20,
    height: 20,
    borderRadius: 10,
    backgroundColor: '#122F45',
    alignItems: 'center',
    justifyContent: 'center',
  },
  emptyBox: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 24,
  },
  emptyText: {
    fontSize: 13,
    color: '#5A6F80',
    textAlign: 'center',
  },
  saveNoticeLink: {
    fontSize: 13,
    fontWeight: '600',
    color: '#122F45',
    textAlign: 'center',
  },
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(16, 42, 64, 0.45)',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 20,
  },
  modalCard: {
    width: '100%',
    maxWidth: 360,
    backgroundColor: '#FFFFFF',
    borderRadius: 20,
    padding: 20,
    gap: 12,
  },
  modalTitle: {
    fontSize: 17,
    fontWeight: '700',
    color: '#102A40',
  },
  modalBody: {
    fontSize: 14,
    lineHeight: 20,
    color: '#475F70',
  },
  modalActions: {
    flexDirection: 'row',
    justifyContent: 'flex-end',
    gap: 10,
    marginTop: 6,
  },
  modalCancel: {
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 12,
    backgroundColor: '#EEF2F5',
  },
  modalCancelText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#334C5E',
  },
  modalAgree: {
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 12,
    backgroundColor: '#122F45',
  },
  modalAgreeText: {
    fontSize: 14,
    fontWeight: '700',
    color: '#FFFFFF',
  },
});
