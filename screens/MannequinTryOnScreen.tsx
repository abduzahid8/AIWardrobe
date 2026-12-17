import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Pressable,
  ScrollView,
  ScrollViewInstance,
  StyleSheet,
  Switch,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { useRoute, type RouteProp } from '@react-navigation/native';
import * as ImagePicker from 'expo-image-picker';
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
import { manualSpec, outfitPasses, toggleGarment, validSpec } from '../src/services/mannequinFit';
import { saveMannequin, restoreMannequin, syncProfile } from '../src/services/mannequinProfile';
import { wardrobeMediaReference } from '../src/services/wardrobeMedia';
import type {
  BodySpec3D,
  GarmentTryOnInput,
  MultiGarmentTryOnResult,
  TryOnGarmentSlot,
} from '../src/types/mannequin';
import useAuthStore from '../store/auth';
import useBodyProfileStore, { selectActiveProfile } from '../store/bodyProfileStore';
import useWardrobeStore from '../store/wardrobeStore';
import useShopCatalogStore from '../store/shopCatalogStore';
import { useSubscriptionGate } from '../src/hooks/useSubscriptionGate';

type Choice = GarmentTryOnInput & { preview: string | number };
function basic(id: string, name: string, slot: TryOnGarmentSlot, preview: number): Choice {
  return { id, name, slot, source: 'catalog', imageUri: 'asset://' + id, preview };
}

const samples = [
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

function choice(item: MannequinTryOnInputItem, source?: 'user' | 'catalog'): Choice[] {
  const slot = resolveSlotForInputItem(item);
  if (slot === 'shoes' || slot === 'accessory') return [];
  const preview = resolveInitialItemImage(item);
  if (typeof preview === 'number') {
    const sample = samples.find((g) => g.preview === preview);
    return sample ? [sample] : [];
  }
  if (!preview || !item.id) return [];
  return [
    {
      id: String(item.id),
      name: item.name || item.subCategory || slot,
      slot,
      imageUri: preview,
      preview,
      source:
        source || (wardrobeMediaReference(preview) || preview.startsWith('file://') ? 'user' : 'catalog'),
    },
  ];
}

function fromRoute(params: RootStackParamList['MannequinTryOn']) {
  return [
    ...(params?.initialGarments ?? []).flatMap((g) => {
      const basic = samples.find((s) => s.imageUri === g.imageUri);
      return basic ? [basic] : choice({ ...g, imageUrl: g.imageUri }, g.source);
    }),
    ...(params?.initialItems ?? []).flatMap((item) => choice(item)),
  ];
}

const tabs = ['Outfit', 'Adjust fit'] as const;
export default function MannequinTryOnScreen() {
  const { params } = useRoute<RouteProp<RootStackParamList, 'MannequinTryOn'>>();
  const nav = useAppNavigation();
  const { width, height } = useWindowDimensions();
  const userId = useAuthStore((state) => state.user?.id);
  const active = useBodyProfileStore(selectActiveProfile);
  const profile = active?.userId === userId ? active : undefined;
  const wardrobe = useWardrobeStore((state) => state.items);
  const catalog = useShopCatalogStore((state) => state.items);
  const { requireFeature } = useSubscriptionGate();
  const defaults = useMemo(
    () =>
      manualSpec('male', profile?.bodyType, profile?.heightConfirmed ? profile.height.valueCm : undefined),
    [profile?.bodyType, profile?.heightConfirmed, profile?.height.valueCm]
  );
  const spec = validSpec(profile?.mannequinSpec) ? profile.mannequinSpec : defaults;
  const brought = useMemo(() => fromRoute(params), [params]);
  const [pieces, setPieces] = useState<Choice[]>(() => outfitPasses(brought));
  const [single, setSingle] = useState(false);
  const [tab, setTab] = useState<(typeof tabs)[number]>('Outfit');
  const [refine, setRefine] = useState(false);
  const [stage, setStage] = useState('');
  const [error, setError] = useState('');
  const [saveNotice, setSaveNotice] = useState('');
  const [render, setRender] = useState<{ key: string; data: MultiGarmentTryOnResult }>();
  const scroll = useRef<ScrollViewInstance>(null);
  const inProgress = useRef(false);
  const autoOpened = useRef(false);
  const latestEdit = useRef(0);
  const available = useMemo(() => {
    const items = [
      ...brought,
      ...samples,
      ...wardrobe.flatMap((item) =>
        choice(
          {
            id: String(item.id),
            name: item.name,
            category: item.category,
            subCategory: item.subCategory,
            imageUrl: item.imageUrl,
            thumbnailUrl: item.thumbnailUrl,
          },
          'user'
        )
      ),
      ...catalog
        .slice(0, 40)
        .flatMap((item) =>
          choice(
            {
              id: String(item.id),
              name: item.name,
              imageUrl: item.imageUrl,
              category: item.category,
              garmentType: item.garmentType,
            },
            'catalog'
          )
        ),
    ];
    const unique = new Map<string, Choice>();
    for (const item of items) if (!unique.has(item.id)) unique.set(item.id, item);
    return [...unique.values()];
  }, [brought, wardrobe, catalog]);

  useEffect(() => {
    setPieces(outfitPasses(brought));
    setSingle(false);
    setRender(undefined);
    setError('');
  }, [brought, userId]);
  useEffect(() => {
    if (userId && !validSpec(profile?.mannequinSpec)) void restoreMannequin(userId).catch(() => undefined);
  }, [userId, profile?.mannequinSpec]);

  const apply = useCallback(
    (next: BodySpec3D) => {
      if (!userId || useAuthStore.getState().user?.id !== userId) return;
      setError('');
      setRender(undefined);
      const id = saveMannequin(userId, next);
      const revision = ++latestEdit.current;
      setSaveNotice('Saving fit…');
      // Keep the final write even when the user navigates away immediately.
      setTimeout(async () => {
        if (latestEdit.current !== revision) return;
        const outcome = await syncProfile(id);
        if (revision === latestEdit.current)
          setSaveNotice(
            outcome === 'synced'
              ? 'Fit saved'
              : outcome === 'needsHeight'
                ? 'Saved on device. Set your height in Body profile to sync.'
                : 'Saved on device. Cloud sync failed.'
          );
      }, 350);
    },
    [userId]
  );

  const pick = useCallback(
    async (camera = false) => {
      if (inProgress.current) return;
      inProgress.current = true;
      try {
        const genderModel = await consentToPhotoAnalysis(refine);
        if (!genderModel) return;
        if (camera && !(await ImagePicker.requestCameraPermissionsAsync()).granted) {
          setError('Enable camera access or choose a photo.');
          return;
        }
        const launch = camera ? ImagePicker.launchCameraAsync : ImagePicker.launchImageLibraryAsync;
        const photo = await launch({ mediaTypes: ['images'], quality: 0.9 });
        if (photo.canceled || !photo.assets[0]?.uri) return;
        setError('');
        setStage('Analyzing 3D proportions…');
        const { bodySpec } = await deriveMannequinFromPhoto({
          photoUri: photo.assets[0].uri,
          genderModel,
          heightCm: profile?.heightConfirmed ? profile.height.valueCm : undefined,
          photoProcessingConsent: true,
          useVlmRefinement: refine,
        });
        apply(bodySpec);
        setTab('Adjust fit');
        scroll.current?.scrollTo({ y: 0 });
      } catch (e) {
        setError(tryOnMessage(e));
      } finally {
        inProgress.current = false;
        setStage('');
      }
    },
    [profile?.heightConfirmed, profile?.height.valueCm, refine, apply]
  );
  useEffect(() => {
    if (params?.autoOpenPhotoPicker && !autoOpened.current) {
      autoOpened.current = true;
      void pick();
    }
  }, [params?.autoOpenPhotoPicker, pick]);

  const key = JSON.stringify([
    userId,
    spec.mannequinBucketId,
    pieces.map((g) => [g.id, g.slot, g.source, g.imageUri]),
  ]);
  const result = render?.key === key ? render.data : null;
  const drape = async () => {
    if (inProgress.current || !pieces.length || !requireFeature('tryOns')) return;
    inProgress.current = true;
    try {
      const allowed = await new Promise<boolean>((resolve) =>
        Alert.alert(
          'Drape on this model?',
          'AIWardrobe sends garment photos and the studio mannequin to Modal. Your body photo stays out of this step. The result is cached. Private garments stay in your account.',
          [
            { text: 'Cancel', style: 'cancel', onPress: () => resolve(false) },
            { text: 'Drape', onPress: () => resolve(true) },
          ],
          { cancelable: true, onDismiss: () => resolve(false) }
        )
      );
      if (!allowed || useAuthStore.getState().user?.id !== userId) return;
      setStage('Draping outfit…');
      setError('');
      scroll.current?.scrollTo({ y: 0 });
      const data = await renderMultiGarmentOutfit({
        mannequinSpec: spec,
        photoProcessingConsent: true,
        garments: pieces,
      });
      setRender({ key, data });
      scroll.current?.scrollTo({ y: 0 });
    } catch (e) {
      setError(tryOnMessage(e));
    } finally {
      inProgress.current = false;
      setStage('');
    }
  };
  function change(items: Choice[]) {
    setPieces(items);
    setRender(undefined);
    setError('');
  }
  const editing = tab === 'Adjust fit';
  const panelWidth = Math.min(width - 40, 340, Math.round(height * (editing ? 0.19 : 0.28)));
  const busy = !!stage;
  return (
    <SafeAreaView style={s.root}>
      <View style={s.header}>
        <Pressable
          testID="mannequinBackBtn"
          accessibilityLabel="Back"
          accessibilityRole="button"
          style={s.icon}
          onPress={() => (nav.canGoBack() ? nav.goBack() : nav.navigate('BodyProfile'))}
        >
          <Ionicons name="chevron-back" size={23} color="#152D40" />
        </Pressable>
        <Text style={s.title}>Fitting room</Text>
        <Pressable
          testID="mannequinBodyProfileBtn"
          accessibilityLabel="Body profile"
          accessibilityRole="button"
          style={s.icon}
          onPress={() => nav.navigate('BodyProfile')}
        >
          <Ionicons name="person-outline" size={21} color="#152D40" />
        </Pressable>
      </View>
      <ScrollView ref={scroll} contentContainerStyle={s.content}>
        <MannequinCanvas
          testID="mannequin-tryon-canvas"
          mannequinSpec={spec}
          compositeUri={editing ? null : result?.resultUrl}
          width={panelWidth}
          height={Math.round((panelWidth * 4) / 3)}
          prefetchFit={tab === 'Adjust fit'}
        />
        {!editing && result && (
          <Text style={s.note} testID="mannequinCompositeMeta">
            {result.cacheHit ? 'Cached outfit · No render used' : 'Dressed front view · AI preview'}
          </Text>
        )}
        <View style={s.tabs}>
          {tabs.map((label) => (
            <Pressable
              key={label}
              accessibilityRole="tab"
              accessibilityState={{ selected: tab === label }}
              testID={label === 'Outfit' ? 'outfitTab' : 'fitTab'}
              onPress={() => {
                setTab(label);
                scroll.current?.scrollTo({ y: 0 });
              }}
              style={[s.tab, tab === label && s.underline]}
            >
              <Text style={[s.heading, tab !== label && s.muted]}>{label}</Text>
            </Pressable>
          ))}
        </View>
        <View pointerEvents={busy ? 'none' : 'auto'} style={s.section}>
          {tab === 'Adjust fit' ? (
            <>
              <MannequinFitControls spec={spec} onChange={apply} />
              {!!saveNotice && (
                <Pressable onPress={() => nav.navigate('BodyProfile')}>
                  <Text style={s.link}>{saveNotice}</Text>
                </Pressable>
              )}
              {spec.source !== 'manual' && (
                <Text testID="mannequinUnknownsBanner" style={s.note}>
                  {spec.framing.replace(/_/g, ' ')} · Lower-body confidence {spec.confidence.lowerBody}
                  {spec.unknowns.length ? '\n' + spec.unknowns.join(' ') : ''}
                </Text>
              )}
            </>
          ) : (
            <>
              <View style={s.between}>
                <View style={s.segment}>
                  {['Single item', 'Outfit'].map((mode, i) => (
                    <Pressable
                      key={mode}
                      testID={i ? 'multiMode' : 'singleMode'}
                      accessibilityRole="button"
                      accessibilityState={{ selected: single === (i === 0) }}
                      style={[s.mode, single === (i === 0) && s.modeActive]}
                      onPress={() => {
                        setSingle(i === 0);
                        if (!i) change(pieces.slice(-1));
                      }}
                    >
                      <Text style={s.label}>{mode}</Text>
                    </Pressable>
                  ))}
                </View>
                <Pressable testID="mannequinClearAllBtn" onPress={() => change([])} hitSlop={10}>
                  <Text style={s.link}>Clear</Text>
                </Pressable>
              </View>
              <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={s.rail}>
                {available.map((item) => {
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
                  <Text style={s.note}>Pick a garment to get started.</Text>
                )}
              </View>
              {pieces.some((item) => item.source === 'catalog' && !item.imageUri.startsWith('asset://')) && (
                <Text style={s.note}>
                  Shop items need verified image rights before they can be draped. Studio samples are ready to
                  use.
                </Text>
              )}
              <Text style={s.note}>
                A jacket, cardigan or hoodie replaces the top. A dress replaces both pieces. Studio feet stay
                unchanged.
              </Text>
            </>
          )}
          <View style={s.buttons}>
            <Pressable style={s.outline} testID="mannequinUploadPhotoBtn" onPress={() => void pick()}>
              <Ionicons name="image-outline" size={18} color="#173A55" />
              <Text style={s.label}>Use a photo</Text>
            </Pressable>
            <Pressable style={s.outline} testID="mannequinTakePhotoBtn" onPress={() => void pick(true)}>
              <Ionicons name="camera-outline" size={18} color="#173A55" />
              <Text style={s.label}>Camera</Text>
            </Pressable>
          </View>
          <Text style={s.note} testID="mannequinPrivacyNotice">
            Body photos are analyzed in memory and discarded. Your profile stores the fit settings.
          </Text>
          <View style={s.between}>
            <Text style={s.label}>Optional OpenRouter refinement</Text>
            <Switch
              accessibilityLabel="Optional OpenRouter refinement"
              value={refine}
              onValueChange={setRefine}
            />
          </View>
          <Text style={s.note} testID="mannequinFitDisclaimer">
            This visual preview cannot predict garment size or guarantee fit.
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
          disabled={busy || (tab === 'Outfit' && !pieces.length)}
          style={[s.primary, !busy && tab === 'Outfit' && !pieces.length && s.disabled]}
          onPress={() => (tab === 'Outfit' ? void drape() : setTab('Outfit'))}
        >
          {busy && <ActivityIndicator color="#FFF" />}
          <Text style={s.primaryLabel}>
            {stage || (tab === 'Adjust fit' ? 'Choose outfit' : single ? 'Drape item' : 'Drape outfit')}
          </Text>
        </Pressable>
      </View>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#FFF' },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 18,
    paddingVertical: 8,
  },
  title: { color: '#102A40', fontWeight: '700', fontSize: 21, letterSpacing: -0.5 },
  icon: {
    height: 40,
    width: 40,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#F2F5F7',
  },
  content: { paddingHorizontal: 20, paddingVertical: 10, gap: 12 },
  section: { gap: 14 },
  tabs: { flexDirection: 'row', borderBottomWidth: 1, borderColor: '#DFE5E8' },
  tab: { alignItems: 'center', flex: 1, paddingVertical: 12 },
  underline: { borderBottomColor: '#18374D', borderBottomWidth: 2 },
  heading: { fontSize: 16, color: '#142F43', fontWeight: '700' },
  muted: { color: '#6D7E8E' },
  between: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    flexWrap: 'wrap',
  },
  segment: { flexDirection: 'row', padding: 3, borderRadius: 20, backgroundColor: '#EDF1F4' },
  mode: { paddingHorizontal: 16, paddingVertical: 8, borderRadius: 18 },
  modeActive: { backgroundColor: 'white' },
  label: { fontWeight: '600', fontSize: 14, color: '#173A55' },
  link: { fontSize: 14, fontWeight: '600', color: '#17617C' },
  rail: { gap: 10 },
  choice: { width: 92, gap: 5 },
  tile: {
    backgroundColor: '#F3F5F6',
    height: 100,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 15,
    borderWidth: 2,
    borderColor: 'transparent',
  },
  thumb: { width: 80, height: 85 },
  chosen: { borderColor: '#144660' },
  check: { position: 'absolute', right: 4, top: 4, padding: 3, borderRadius: 20, backgroundColor: '#144660' },
  itemName: { fontSize: 12, lineHeight: 16, color: '#243F54', textAlign: 'center' },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  chip: {
    backgroundColor: '#E7EFF3',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: 16,
    maxWidth: '100%',
  },
  note: { fontSize: 13, color: '#52697B', lineHeight: 18 },
  buttons: { flexDirection: 'row', gap: 10 },
  outline: {
    flex: 1,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: '#CED8E0',
    paddingVertical: 12,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  footer: { paddingHorizontal: 20, paddingVertical: 10, borderTopWidth: 1, borderColor: '#EDF1F4', gap: 9 },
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
  error: { color: '#9D3623', fontSize: 14, lineHeight: 19 },
});
