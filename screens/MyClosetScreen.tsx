import {savedQuartetReason} from '../src/services/savedOutfitContract';
import * as ImageManipulator from 'expo-image-manipulator';
import readinessLogger from '../src/utils/logger';
import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { View, TouchableOpacity, StyleSheet, Dimensions, ScrollView, FlatList, ActivityIndicator, Alert, TextInput, TextInputInstance, StatusBar, Platform, Linking, Modal, Pressable,  } from 'react-native'
import { ScaledText } from '../components/ui/ScaledText';
import { OutfitCollagePreview } from '../components/ui/OutfitCollagePreview';

import { WardrobeCapacityNotice } from '../components/WardrobeCapacityNotice';
import { TrialCountdownBanner } from '../components/TrialCountdownBanner';
import WearLogButton from '../components/WearLogButton';
import GenerateOutfitButton from '../features/outfit-generator/components/GenerateOutfitButton';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { useFocusEffect, useIsFocused } from '@react-navigation/native';
import { useAppNavigation } from '../hooks/useAppNavigation';
import * as Haptics from 'expo-haptics';
import Animated, {
    FadeIn,
    FadeInUp,
    FadeInDown,
    FadeOut,
    FadeOutDown,
    ZoomIn,
    ZoomOut,
    useSharedValue,
    useAnimatedStyle,
    withRepeat,
    withSequence,
    withTiming,
    Easing,
    cancelAnimation
} from 'react-native-reanimated';
import { BlurView } from 'expo-blur';
import * as ImagePicker from 'expo-image-picker';
import { LinearGradient } from 'expo-linear-gradient';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../lib/supabase';
import { LiquidGlass2026Theme } from '../constants/LiquidGlass2026Theme';
import Config from '../src/config/env';
import useAuthStore from '../store/auth';
import useWardrobeStore from '../store/wardrobeStore';
import useShopCatalogStore from '../store/shopCatalogStore';
import { resolveOutfitCollageItemsWithMaps, resolvePieceTarget } from '../src/utils/outfitCollage';
import type { OutfitCollageItem } from '../components/ui/OutfitCollagePreview';
import type { Outfit } from '../src/types/domain';

function humanizePieceLabel(item: { id?: unknown; image?: unknown; category?: unknown; name?: unknown }, index: number) {
    const macro = typeof item.category === 'string' ? item.category.toLowerCase() : '';
    const map: Record<string, string> = {
        top: 'Top',
        upper_body: 'Top',
        bottom: 'Bottom',
        lower_body: 'Bottom',
        shoes: 'Shoes',
        outerwear: 'Outerwear',
        dress: 'Dress',
        accessory: 'Accessory',
    };
    if (macro && map[macro]) return map[macro];
    const name = typeof item.name === 'string' ? item.name : '';
    if (name && name.length <= 18) return name;
    return `Piece ${index + 1}`;
}
import { ExternalAIService } from '../src/services/externalAIService';
import { BASIC_CLOTHING_ITEMS } from '../data/basicClothingItems';
import { ClosetClothingItem } from '../features/outfit-generator/types';
import { toClosetItem, compactClothingImage } from '../src/utils/closetItem';
import { getThumbnailUrl, getMiniImageUrl } from '../src/utils/imageUrl';
import { createLogger } from '../src/utils/logger';
import { useTranslation } from 'react-i18next';
import { perfMark, perfMeasure, perfAction, perfScreenReady } from '../src/utils/perf';

const logger = createLogger('MyCloset');

const GLASS = {
    bg: 'rgba(255, 255, 255, 0.55)',
    bgLight: 'rgba(255, 255, 255, 0.35)',
    border: 'rgba(255, 255, 255, 0.7)',
    accent: '#007AFF',
    accentGlow: 'rgba(0, 122, 255, 0.25)',
    textPrimary: '#1C1C1E',
    textSecondary: 'rgba(60, 60, 67, 0.6)',
};

const LiquidGlassSpinner = () => {
    const rotation = useSharedValue(0);
    const pulse = useSharedValue(1);
    const innerPulse = useSharedValue(0.6);

    useEffect(() => {
        rotation.value = withRepeat(withTiming(360, { duration: 2400, easing: Easing.linear }), -1, false);
        pulse.value = withRepeat(
            withSequence(
                withTiming(1.08, { duration: 1200, easing: Easing.inOut(Easing.sin) }),
                withTiming(1, { duration: 1200, easing: Easing.inOut(Easing.sin) })
            ), -1, true
        );
        innerPulse.value = withRepeat(
            withSequence(
                withTiming(1, { duration: 1800, easing: Easing.inOut(Easing.sin) }),
                withTiming(0.6, { duration: 1800, easing: Easing.inOut(Easing.sin) })
            ), -1, true
        );

        return () => {
            cancelAnimation(rotation);
            cancelAnimation(pulse);
            cancelAnimation(innerPulse);
        };
    }, []);

    const outerStyle = useAnimatedStyle(() => ({ transform: [{ scale: pulse.value }] }));
    const ringStyle = useAnimatedStyle(() => ({ transform: [{ rotate: `${rotation.value}deg` }] }));
    const glowStyle = useAnimatedStyle(() => ({ opacity: innerPulse.value }));

    return (
        <Animated.View style={[styles.spinnerContainer, outerStyle]}>
            <Animated.View style={[styles.spinnerGlow, glowStyle]} />
            <Animated.View style={[styles.spinnerRing, ringStyle]}>
                <LinearGradient
                    colors={['rgba(0,122,255,0.6)', 'rgba(0,122,255,0)', 'rgba(0,122,255,0.3)']}
                    start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }}
                    style={styles.spinnerRingGradient}
                />
            </Animated.View>
            <BlurView intensity={40} tint="light" style={styles.spinnerInner}>
                <Ionicons name="sparkles" size={28} color={GLASS.accent} />
            </BlurView>
        </Animated.View>
    );
};

const { width, height } = Dimensions.get('window');
const { colors, spacing, radius, typography } = LiquidGlass2026Theme;

import { mapCategoryToType, mapColorToId, normalizeCategory, getMacroCategory, canonicalizeMacroCategory } from '../src/utils/mappingUtils';
import { ExpoImage as Image } from '../src/components/MediaImage';


// Pre-compiled category RegExp objects — avoids creating new RegExp instances
// on every filter pass (100 items × 8 keywords = 800 allocations per keystroke).
const CATEGORY_REGEXES = {
    tops: /\b(shirt|blouse|pullover|hoodie|sweater|t-shirt|tshirt|polo|cardigan)\b/i,
    bottoms: /\b(pant|skirt|jean|trouser|short|legging)\b/i,
    shoes: /\b(sneaker|boot|sandal|heel|loafer|slipper)\b/i,
    accessories: /\b(bag|hat|scarf|belt|sunglasses|watch|jewelry)\b/i,
};

// ── AI clothing analysis helpers ────────────────────────────────────────────
// (Moved to mappingUtils.ts)

// ClothingItem is now exported as ClosetClothingItem from features/outfit-generator/types.ts
// This alias preserves backward compatibility within this file.
type ClothingItem = ClosetClothingItem;

// ── Memoized collection card — resolves collage OUTSIDE the cell ─────────
// Previously renderItem called resolveOutfitCollageItems(outfit, storeItems,
// shopCatalogItems) per card, rebuilding 2× Map(W+S) per card → O(N×(W+S))
// on the JS thread mid-scroll (freeze). Now the parent pre-resolves all
// collages once per data change (maps built once) and passes the 4-item
// array down; the cell is memoized on outfit.id + items identity.
const MemoCollectionCard = React.memo(function MemoCollectionCard({
    outfit,
    items,
    onPress,
}: {
    outfit: Outfit;
    items: OutfitCollageItem[];
    onPress: (outfit: Outfit) => void;
}) {
    const handlePress = React.useCallback(() => onPress(outfit), [onPress, outfit]);
    return (
        <TouchableOpacity
            style={styles.outfitCard}
            onPress={handlePress}
            activeOpacity={0.85}
            accessibilityRole="button"
            accessibilityLabel={`${outfit.occasion || 'Saved outfit'} outfit, open details`}
        >
            <OutfitCollagePreview items={items} backgroundColor="#F9FBFF" footerInset={44} />
            <View style={styles.outfitCardOverlay}>
                <ScaledText style={styles.outfitCardOccasion} numberOfLines={1}>
                    {outfit.occasion}
                </ScaledText>
                <Ionicons name="heart" size={14} color="#E05C5C" />
            </View>
        </TouchableOpacity>
    );
});

// Category Chip from Design
const FilterChip = ({
    label,
    enText,
    isSelected,
    onPress
}: {
    label: string;
    enText?: string;
    isSelected: boolean;
    onPress: () => void;
}) => {
    return (
        <TouchableOpacity
            style={[
                styles.filterChip,
                isSelected ? styles.filterChipSelected : styles.filterChipUnselected
            ]}
            onPress={() => {
                Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                onPress();
            }}
            activeOpacity={0.8}
            accessibilityLabel={`${label} filter`}
            accessibilityRole="button"
            accessibilityState={{ selected: isSelected }}
        >
            <ScaledText
                style={[
                    styles.filterChipText,
                    isSelected ? styles.filterChipTextSelected : styles.filterChipTextUnselected
                ]}
                enText={enText}
            >
                {label}
            </ScaledText>
        </TouchableOpacity>
    );
};

// Premium Clothing Grid Item
const ClothingGridItem = React.memo(({
    item,
    index,
    onPress,
    onGenerateOutfit,
    isAnchorSelected,
    t
}: {
    item: ClothingItem;
    index: number;
    onPress: () => void;
    onGenerateOutfit?: (item: ClothingItem) => void;
    isAnchorSelected?: boolean;
    t: (key: string) => string;
}) => {
    const rawImageUrl = compactClothingImage(item);
    let finalImageSource: string | null = rawImageUrl
        ? (rawImageUrl.startsWith('http') ? (getThumbnailUrl(rawImageUrl) || rawImageUrl) : rawImageUrl)
        : null;

    if (rawImageUrl && rawImageUrl.startsWith('basic_clothing_')) {
        const basicId = rawImageUrl.replace('basic_clothing_', '');
        const basicItem = BASIC_CLOTHING_ITEMS.find(b => b.id === basicId);
        if (basicItem && basicItem.image) {
            finalImageSource = basicItem.image;
        }
    }

    return (
        <TouchableOpacity
            style={styles.gridItemContainer}
            onPress={() => {
                Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                onPress();
            }}
            activeOpacity={0.9}
            accessibilityLabel={`${item.category || item.type || t('wardrobe.clothing')} item${item.color ? `, ${item.color}` : ''}`}
            accessibilityRole="button"
        >
            <Animated.View style={[
                styles.gridItem,
                isAnchorSelected && styles.gridItemAnchorSelected,
            ]}>
                <View style={styles.imageContainer}>
                    {finalImageSource ? (
                        <Image
                            source={finalImageSource}
                            style={styles.itemImage}
                            contentFit="cover"
                            cachePolicy="memory-disk"
                            allowDownscaling
                            priority={index < 6 ? 'high' : 'normal'}
                            recyclingKey={finalImageSource}
                        />
                    ) : (
                        <View style={styles.itemPlaceholder}>
                            <Ionicons name="shirt-outline" size={32} color={colors.text.tertiary} />
                        </View>
                    )}
                </View>
                {onGenerateOutfit && (
                    <GenerateOutfitButton
                        item={item}
                        onPress={onGenerateOutfit}
                        accessibilityLabel={`Generate outfit with ${item.category || item.type || 'this item'}`}
                    />
                )}
            </Animated.View>
        </TouchableOpacity>
    );
}, (prevProps, nextProps) => {
    return (
        (prevProps.item.id || prevProps.item._id) === (nextProps.item.id || nextProps.item._id) &&
        compactClothingImage(prevProps.item) === compactClothingImage(nextProps.item) &&
        prevProps.item.image === nextProps.item.image &&
        prevProps.item.imageUrl === nextProps.item.imageUrl &&
        prevProps.item.thumbnailUrl === nextProps.item.thumbnailUrl &&
        prevProps.item.category === nextProps.item.category &&
        prevProps.item.color === nextProps.item.color &&
        prevProps.index === nextProps.index &&
        prevProps.isAnchorSelected === nextProps.isAnchorSelected &&
        prevProps.onGenerateOutfit === nextProps.onGenerateOutfit
    );
});

// Lazy-loaded video player — only evaluates `expo-video` and `closet.mov`
// when Closet is focused AND empty.
const ClosetVideoPlayerInner = React.memo(() => {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const { useVideoPlayer, VideoView } = require('expo-video') as typeof import('expo-video');
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const source = require('../assets/videos/closet.mov');
    const player = useVideoPlayer(source, (p) => {
        p.loop = true;
        p.muted = true;
        try { p.play(); } catch (e) { }
    });

    useEffect(() => {
        return () => {
            try { player.pause(); } catch (e) { }
        };
    }, [player]);

    return (
        <VideoView
            style={styles.video}
            player={player}
            allowsPictureInPicture={false}
            contentFit="contain"
        />
    );
});
ClosetVideoPlayerInner.displayName = 'ClosetVideoPlayerInner';

// Component to handle video play state and memory cleanup
const ClosetVideoPlayer = React.memo(() => {
    const isFocused = useIsFocused();
    if (!isFocused) {
        return null; // Unmount native view & player to free video decoder memory on hidden tabs
    }
    return <ClosetVideoPlayerInner />;
});

const MyClosetScreen = () => {
    const navigation = useAppNavigation();
    const { t } = useTranslation();

    // ── Performance timing ────────────────────────────────────────────────────
    React.useEffect(() => {
        perfMark('MyClosetScreen:mount');
        return () => {
            if (__DEV__) readinessLogger.debug(String('[PERF] 👗 MyClosetScreen unmounted'), []);
        };
    }, []);
    const [items, setItems] = useState<ClothingItem[]>([]);
    const storeItems = useWardrobeStore((state) => state.items);

    // Sync local items state with Zustand store items reactively
    useEffect(() => {
        if (storeItems && storeItems.length > 0) {
            // Normalize once per store update and retain compact image references.
            const mappedFromStore: ClothingItem[] = storeItems.map(toClosetItem);
            setItems(mappedFromStore);
            hasItemsRef.current = mappedFromStore.length > 0;
            setLoading(false);
        } else {
            setItems([]);
            hasItemsRef.current = false;
        }
    }, [storeItems]);

    // Skip re-fetching if the user just switched tabs momentarily.
    // Upload/delete operations call loadItems() directly, bypassing this TTL.
    const CLOSET_REFRESH_TTL_MS = 60_000; // 60 seconds
    // Start at 0 so the FIRST focus always fetches — initializing to
    // Date.now() left `loading=true` forever on cold start when the store
    // was still empty (spinner stuck, page never loads).
    const lastClosetFetchRef = React.useRef<number>(0);
    // Track whether we have items already visible so silent=true can be passed
    // without reading items.length inside useFocusEffect (which would recreate
    // the callback on every load and defeat the TTL guard).
    const hasItemsRef = React.useRef<boolean>(false);

    // Updated Category filters to match design
    const CATEGORIES = [
        { id: 'favorite', label: t('closet.favorite'), icon: 'heart' },
        { id: 'all', label: t('closet.all'), icon: 'grid' },
        { id: 'tops', label: t('closet.tops'), icon: 'shirt' },
        { id: 'bottoms', label: t('closet.bottoms'), icon: 'bookmark' },
        { id: 'shoes', label: t('closet.shoes'), icon: 'footsteps' },
        { id: 'accessories', label: t('closet.accessories'), icon: 'glasses' },
    ];

    const [filteredItems, setFilteredItems] = useState<ClothingItem[]>([]);
    const [loading, setLoading] = useState(() => {
        const currentItems = useWardrobeStore.getState().items;
        return !currentItems || currentItems.length === 0;
    });
    const [selectedCategory, setSelectedCategory] = useState('all');
    const [viewMode, setViewMode] = useState<'clothes' | 'collections'>('clothes');
    const [searchQuery, setSearchQuery] = useState('');
    const [debouncedSearchQuery, setDebouncedSearchQuery] = useState('');
    const [isSearching, setIsSearching] = useState(false);
    // Ref for explicit keyboard dismissal — without it the keyboard covers
    // the tab bar with no escape (submit did nothing, drag didn't dismiss).
    const searchInputRef = React.useRef<TextInputInstance>(null);
    const dismissSearchKeyboard = React.useCallback(() => {
        searchInputRef.current?.blur();
    }, []);
    const [filterCategory, setFilterCategory] = useState('All');
    const [selectedCollectionFilter, setSelectedCollectionFilter] = useState('all');

    // AI Studio State
    const user = useAuthStore((state) => state.user);
    const [isUploadingOverlay, setIsUploadingOverlay] = useState(false);
    const [uploadStatusMsg, setUploadStatusMsg] = useState('');

    // Trial banners (countdown + expired upsell) render themselves —
    // no gating here; expired users keep full access to this screen.

    // ── Saved outfits for collections view ────────────────────────────────────
    // Home swipe-likes (savedFrom='home', collectionCategory='saved') land here.
    // Single-clothing saves go to Profile → Saved Looks instead.
    const outfits = useWardrobeStore((state) => state.outfits);
    const shopCatalogItems = useShopCatalogStore((state) => state.items);

    // Lookup Maps built ONCE per data change and shared by every card.
    // (Same pattern as ProfileScreen — fixes O(N×(W+S)) scroll freeze.)
    const wardrobeMap = useMemo(
        () => new Map(storeItems.map((i) => [String((i as { id?: unknown }).id), i])),
        [storeItems],
    );
    const shopMap = useMemo(
        () => new Map(shopCatalogItems.map((i) => [String((i as { id?: unknown }).id), i])),
        [shopCatalogItems],
    );

    const savedOutfits = useMemo(() => outfits.filter((o: Outfit) => o.saved && o.itemIds.length===4 && !savedQuartetReason(resolveOutfitCollageItemsWithMaps(o,wardrobeMap,shopMap))), [outfits,wardrobeMap,shopMap]);
    // "Saved" collection = Home likes. Occasion filters still work via o.occasion.
    const visibleSavedOutfits = useMemo(() => {
        if (selectedCollectionFilter === 'all') return savedOutfits;
        if (selectedCollectionFilter === 'saved') {
            return savedOutfits.filter(
                (o) => (o as Outfit).collectionCategory === 'saved' || (o as Outfit).savedFrom === 'home',
            );
        }
        return savedOutfits.filter((o) => o.occasion === selectedCollectionFilter);
    }, [savedOutfits, selectedCollectionFilter]);
    // Pre-resolve all visible collages once per data change — renderItem
    // becomes a pure memoized cell lookup (no Map rebuilds mid-scroll).
    const collageByOutfitId = useMemo(() => {
        const m = new Map<string, OutfitCollageItem[]>();
        for (const o of visibleSavedOutfits) {
            m.set(o.id, resolveOutfitCollageItemsWithMaps(o, wardrobeMap, shopMap));
        }
        return m;
    }, [visibleSavedOutfits, wardrobeMap, shopMap]);

    // ── Outfit detail (Profile-style Saved Looks preview) ───────────────────
    // Tapping a collection card opens the full outfit instead of navigating
    // to the AI generator.
    const [selectedOutfit, setSelectedOutfit] = useState<Outfit | null>(null);
    const [showUploadSheet, setShowUploadSheet] = useState(false);

    const selectedCollage = useMemo(() => {
        if (!selectedOutfit) return [];
        const cached = collageByOutfitId.get(selectedOutfit.id);
        if (cached) return cached;
        return resolveOutfitCollageItemsWithMaps(selectedOutfit, wardrobeMap, shopMap);
    }, [selectedOutfit, collageByOutfitId, wardrobeMap, shopMap]);

    const selectedTargets = useMemo(
        () => selectedCollage.map((piece) => resolvePieceTarget(piece, storeItems, shopCatalogItems)),
        [selectedCollage, storeItems, shopCatalogItems],
    );

    const handleOutfitPress = useCallback((outfit: Outfit) => {
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
        setSelectedOutfit(outfit);
    }, []);

    const handleSelectedPiecePress = useCallback((index: number) => {
        const piece = selectedCollage[index];
        if (!piece) return;
        const target = selectedTargets[index];
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
        if (target?.kind === 'wardrobe') {
            const wardrobeId = String(target.item.id);
            setSelectedOutfit(null);
            navigation.navigate('ClothingDetail', {
                itemId: wardrobeId,
                fullItem: target.item,
            });
            return;
        }
        const pieceAny = piece as { id?: string | number; name?: unknown };
        setSelectedOutfit(null);
        navigation.navigate('Main', {
            screen: 'Inspo',
            params: {
                focusShopItemId: String(pieceAny.id ?? ''),
                focusShopItemName: typeof pieceAny.name === 'string' ? pieceAny.name : undefined,
            },
        });
    }, [selectedCollage, selectedTargets, navigation]);

    const handleUnsaveSelectedOutfit = useCallback(async () => {
        if (!selectedOutfit) return;
        try {
            await useWardrobeStore.getState().unsaveOutfit(selectedOutfit.id);
            Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
            setSelectedOutfit(null);
        } catch { Alert.alert(t('common.error'), t('wardrobeItems.failedSaveChanges')); }
    }, [selectedOutfit, t]);

    // Handler: tap "Generate Outfit" on a card — navigate to AIOutfit with the item as anchor
    const handleGenerateOutfit = useCallback((item: ClothingItem) => {
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium);
        // Resolve the true macro slot from BOTH category and type/subtype.
        // getMacroCategory checks outerwear keywords (blazer/jacket/coat/...)
        // before falling back, so a blazer stored under category "top" still
        // resolves to "outerwear" (main-top/layer) instead of "top".
        const anchorMacro = getMacroCategory(
            item.category || '',
            [item.type, item.itemType, item.name].filter(Boolean).join(' '),
        );
        navigation.navigate('AIOutfit', {
            source: 'wardrobe',
            baseItemId: item.id || item._id,
            baseItem: {
                id: item.id || item._id || '',
                imageUrl: item.imageUrl || item.image,
                name: item.name || item.type || item.itemType || item.category,
                type: item.type || item.itemType || item.category,
                macroCategory: anchorMacro,
                color: item.color,
                category: item.category,
                description: item.description,
            } as any,
        });
    }, [navigation]);

    // ── Grid perf: O(1) lookup + stable renderItem + getItemLayout ──────────
    // Previously renderItem was an inline closure calling
    // storeItems.find(...) per tap (O(n) scan) — every setFilteredItems
    // recreated all closures and defeated ClothingGridItem's memo compare.
    const gridItemById = useMemo(() => {
        const m = new Map<string, (typeof storeItems)[number]>();
        for (const s of storeItems) {
            const key = String((s as { id?: unknown }).id ?? (s as unknown as { _id?: unknown })._id ?? '');
            if (key) m.set(key, s);
        }
        return m;
    }, [storeItems]);

    const handleGridPress = useCallback((gridItem: ClothingItem) => {
        Haptics.selectionAsync();
        const key = String(gridItem.id ?? (gridItem as unknown as { _id?: unknown })._id ?? '');
        const domainItem = gridItemById.get(key);
        if (domainItem) {
            navigation.navigate('ClothingDetailEditor', {
                imageUri: domainItem.imageUrl,
                detectedType: domainItem.subCategory || domainItem.category,
                detectedColor: mapColorToId(domainItem.primaryColor),
                detectedMaterial: domainItem.material,
                detectedDescription: domainItem.name,
                existingItem: domainItem,
            });
        } else {
            navigation.navigate('ClothingDetail', {
                itemId: String(gridItem.id ?? (gridItem as unknown as { _id?: string })._id ?? ''),
                fullItem: gridItem,
            });
        }
    }, [gridItemById, navigation]);

    const renderGridItem = useCallback(({ item, index }: { item: ClothingItem; index: number }) => (
        <ClothingGridItem
            item={item}
            index={index}
            onPress={() => handleGridPress(item)}
            onGenerateOutfit={handleGenerateOutfit}
            isAnchorSelected={false}
            t={t}
        />
    ), [handleGridPress, handleGenerateOutfit, t]);

    const gridKeyExtractor = useCallback((item: ClothingItem, index: number) => item._id || item.id || String(index), []);
    const collectionKeyExtractor = useCallback((item: Outfit) => item.id, []);
    const renderCollectionItem = useCallback(({ item: outfit }: { item: Outfit }) => (
        <MemoCollectionCard
            outfit={outfit}
            items={collageByOutfitId.get(outfit.id) ?? []}
            onPress={handleOutfitPress}
        />
    ), [collageByOutfitId, handleOutfitPress]);

    // 2-col grid: cell width = (screen - 32 padding - 12 gutter) / 2,
    // image is 3:4 portrait → row height is deterministic for virtualization.
    const gridGetItemLayout = useCallback((_data: unknown, index: number) => {
        const cellWidth = (width - 32 - 12) / 2;
        const cellHeight = Math.ceil((cellWidth * 4) / 3 + 12);
        const row = Math.floor(index / 2);
        return { length: cellHeight, offset: cellHeight * row, index };
    }, []);

    // 2-col collection grid: outfitCard has aspectRatio 0.8 + margin 6.
    const collectionGetItemLayout = useCallback((_data: unknown, index: number) => {
        const cellWidth = (width - 32) / 2 - 12;
        const rowHeight = Math.ceil(cellWidth / 0.8 + 12);
        const row = Math.floor(index / 2);
        return { length: rowHeight, offset: rowHeight * row, index };
    }, []);

    const listFooterElement = useMemo(() => <View style={{ height: 100 }} />, []);

    // AI Studio Upload & Auto-Generate Logic (Serverless - External AI)
    const pickImage = async (useCamera = false) => {
        try {
            const options: ImagePicker.ImagePickerOptions = {
                mediaTypes: ['images'],
                allowsEditing: true,
                quality: 0.8,
                base64: true,
            };

            let result;
            if (useCamera) {
                const current = await ImagePicker.getCameraPermissionsAsync();
                if (!current.granted) {
                    if (!current.canAskAgain) {
                        Alert.alert(
                            t('myCloset.cameraAccessDisabled'),
                            t('myCloset.enableCameraAccess'),
                            [
                                { text: t('common.cancel'), style: 'cancel' },
                                {
                                    text: t('myCloset.openSettings'),
                                    onPress: () => Platform.OS === 'ios' ? Linking.openURL('app-settings:') : Linking.openSettings(),
                                },
                            ]
                        );
                        return;
                    }
                    const { status } = await ImagePicker.requestCameraPermissionsAsync();
                    if (status !== 'granted') {
                        Alert.alert(t('myCloset.permissionNeeded'), t('myCloset.cameraPermissionRequired'));
                        return;
                    }
                }
                result = await ImagePicker.launchCameraAsync(options);
            } else {
                if (typeof ImagePicker.getMediaLibraryPermissionsAsync === 'function') {
                    const current = await ImagePicker.getMediaLibraryPermissionsAsync();
                    if (!current.granted) {
                        if (!current.canAskAgain) {
                            Alert.alert(
                                t('myCloset.permissionNeeded'),
                                t('myCloset.galleryPermissionNeeded'),
                                [
                                    { text: t('common.cancel'), style: 'cancel' },
                                    {
                                        text: t('myCloset.openSettings'),
                                        onPress: () => Platform.OS === 'ios' ? Linking.openURL('app-settings:') : Linking.openSettings(),
                                    },
                                ]
                            );
                            return;
                        }
                        const { status } = await ImagePicker.requestMediaLibraryPermissionsAsync();
                        if (status !== 'granted') {
                            Alert.alert(t('myCloset.permissionNeeded'), t('myCloset.galleryPermissionNeeded'));
                            return;
                        }
                    }
                }
                result = await ImagePicker.launchImageLibraryAsync(options);
            }

            if (!result.canceled && result.assets[0]) {
                const asset = result.assets[0];
                // Bound AI payload size and normalize HEIC/PNG camera assets to JPEG.
                const width = asset.width || 0;
                const height = asset.height || 0;
                const longestSide = Math.max(width, height);
                const resized = await ImageManipulator.manipulateAsync(
                    asset.uri,
                    longestSide > 1280
                        ? [{ resize: width >= height ? { width: 1280 } : { height: 1280 } }]
                        : [],
                    { compress: 0.8, format: ImageManipulator.SaveFormat.JPEG, base64: true },
                );
                await runMagicPipeline(resized.base64 || null, resized.uri || asset.uri);
            }
        } catch (error: any) {
            const msg: string = error?.message ?? '';
            if (useCamera && (msg.toLowerCase().includes('simulator') || msg.toLowerCase().includes('not available'))) {
                Alert.alert(t('myCloset.simulatorDetected'), t('myCloset.cameraNotAvailable'));
            } else {
                console.error('Image picker error:', error);
                Alert.alert(t('common.error'), useCamera ? t('myCloset.failedOpenCamera') : t('myCloset.uploadError'));
            }
        }
    };

    const runMagicPipeline = async (b64: string | null, localUri?: string) => {
        if (!b64 && !localUri) {
            Alert.alert(t('common.error'), t('myCloset.couldNotReadImage'));
            return;
        }

        const fallbackImageUri = localUri || (b64 ? (b64.startsWith('data:') ? b64 : `data:image/jpeg;base64,${b64}`) : '');
        if (!b64) {
            navigation.navigate('ClothingDetailEditor', {
                imageUri: fallbackImageUri,
                detectedType: 'tops',
                detectedColor: 'black',
            });
            return;
        }

        // Ensure base64 has proper data URI prefix for the API
        const imageData = b64.startsWith('data:') ? b64 : `data:image/jpeg;base64,${b64}`;

        setIsUploadingOverlay(true);
        setUploadStatusMsg(t('myCloset.identifyingType'));

        try {
            if (__DEV__) readinessLogger.debug(String('[MyCloset] Starting AI Studio photo processing...'), []);

            // Classification preserves the original photo.
            const result = await ExternalAIService.processStudioPhoto(imageData);

            if (__DEV__) readinessLogger.debug(String('[MyCloset] AI Studio result:'), [{
                success: result.success,
                hasImageUrl: !!result.imageUrl,
                hasCutoutUrl: !!result.cutoutUrl,
                hasClassification: !!result.classification,
                processingTimeMs: result.processingTimeMs,
            }]);

            if (!result.success || !result.classification) {
                console.warn('[MyCloset] AI classification unavailable, opening manual editor with photo:', result.errorMessage);
                setIsUploadingOverlay(false);
                navigation.navigate('ClothingDetailEditor', {
                    imageUri: localUri || result.imageUrl || imageData,
                    detectedType: 'tops',
                    detectedColor: 'black',
                });
                return;
            }

            setUploadStatusMsg(t('myCloset.identifyingType'));

            const cat = (result.classification?.category || '').toLowerCase();
            const sec = (result.classification?.section || '').toLowerCase();

            setIsUploadingOverlay(false);
            Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);

            // Navigate to editor for user review before saving
            navigation.navigate('ClothingDetailEditor', {
                imageUri: localUri || result.imageUrl || imageData,
                detectedType: mapCategoryToType(cat, sec),
                detectedColor: mapColorToId(result.classification?.attributes?.color || ''),
                detectedStyle: result.classification?.attributes?.style,
                detectedMaterial: result.classification?.attributes?.material ?? undefined,
                aiConfidence: result.classification?.confidence,
                detectedDescription: result.description ?? undefined,
            });

        } catch (error: any) {
            console.warn('[MyCloset] AI Studio fallback to editor:', error);
            setIsUploadingOverlay(false);
            navigation.navigate('ClothingDetailEditor', {
                imageUri: fallbackImageUri,
                detectedType: 'tops',
                detectedColor: 'black',
            });
        } finally {
            setIsUploadingOverlay(false);
        }
    };

    const openLegacyCamera = async () => {
        try {
            const { status } = await ImagePicker.requestCameraPermissionsAsync();
            if (status !== 'granted') {
                Alert.alert(t('myCloset.permissionNeeded'), t('myCloset.cameraPermissionRequired'));
                return;
            }

            const result = await ImagePicker.launchCameraAsync({
                mediaTypes: ['images'],
                allowsEditing: false,
                quality: 0.8,
                base64: true,
            });

            if (!result.canceled && result.assets[0]) {
                const asset = result.assets[0];
                const width = asset.width || 0;
                const height = asset.height || 0;
                const longestSide = Math.max(width, height);
                const resized = await ImageManipulator.manipulateAsync(
                    asset.uri,
                    longestSide > 1280
                        ? [{ resize: width >= height ? { width: 1280 } : { height: 1280 } }]
                        : [],
                    { compress: 0.85, format: ImageManipulator.SaveFormat.JPEG, base64: true },
                ).catch(() => ({ uri: asset.uri, base64: asset.base64 ?? undefined }));
                const resolvedB64 = resized.base64 || asset.base64 || '';
                const resolvedUri = resized.uri || asset.uri || (
                    resolvedB64
                        ? (resolvedB64.startsWith('data:') ? resolvedB64 : `data:image/jpeg;base64,${resolvedB64}`)
                        : ''
                );

                setIsUploadingOverlay(true);
                setUploadStatusMsg(t('myCloset.analyzingClothing'));
                try {
                    const aiResult = resolvedB64
                        ? await ExternalAIService.classifyOnly(resolvedB64)
                        : null;
                    if (aiResult?.success && aiResult.classification) {
                        const cat = (aiResult.classification.category || '').toLowerCase();
                        const sec = (aiResult.classification.section || '').toLowerCase();
                        navigation.navigate('ClothingDetailEditor', {
                            imageUri: resolvedUri || aiResult.imageUrl,
                            detectedType: mapCategoryToType(cat, sec),
                            detectedColor: mapColorToId(aiResult.classification.attributes?.color || ''),
                            detectedStyle: aiResult.classification.attributes?.style,
                            detectedMaterial: aiResult.classification.attributes?.material ?? undefined,
                            aiConfidence: aiResult.classification.confidence,
                        });
                    } else {
                        navigation.navigate('ClothingDetailEditor', {
                            imageUri: resolvedUri,
                            detectedType: 'tops',
                            detectedColor: 'black',
                        });
                    }
                } catch {
                    navigation.navigate('ClothingDetailEditor', {
                        imageUri: resolvedUri,
                        detectedType: 'tops',
                        detectedColor: 'black',
                    });
                } finally {
                    setIsUploadingOverlay(false);
                }
            }
        } catch (error: any) {
            const msg: string = error?.message ?? '';
            if (msg.toLowerCase().includes('simulator') || msg.toLowerCase().includes('not available')) {
                Alert.alert(t('myCloset.simulatorDetected'), t('myCloset.cameraNotAvailable'));
            } else {
                console.error('Legacy camera error:', error);
                Alert.alert(t('common.error'), t('myCloset.failedOpenCamera'));
            }
        }
    };

    const pickVideoFromGallery = async () => {
        try {
            if (typeof ImagePicker.getMediaLibraryPermissionsAsync === 'function') {
                const current = await ImagePicker.getMediaLibraryPermissionsAsync();
                if (!current.granted) {
                    if (!current.canAskAgain) {
                        Alert.alert(
                            t('myCloset.permissionNeeded'),
                            t('myCloset.galleryPermissionNeeded'),
                            [
                                { text: t('common.cancel'), style: 'cancel' },
                                {
                                    text: t('myCloset.openSettings'),
                                    onPress: () =>
                                        Platform.OS === 'ios'
                                            ? Linking.openURL('app-settings:')
                                            : Linking.openSettings(),
                                },
                            ]
                        );
                        return;
                    }
                    const { status } = await ImagePicker.requestMediaLibraryPermissionsAsync();
                    if (status !== 'granted') {
                        Alert.alert(t('myCloset.permissionNeeded'), t('myCloset.galleryPermissionNeeded'));
                        return;
                    }
                }
            }
            const result = await ImagePicker.launchImageLibraryAsync({
                mediaTypes: ['videos'],
                allowsEditing: false,
                quality: 1,
                shouldDownloadFromNetwork: true,
                ...(ImagePicker.VideoExportPreset?.H264_1280x720 !== undefined
                    ? { videoExportPreset: ImagePicker.VideoExportPreset.H264_1280x720 }
                    : {}),
            });
            if (!result.canceled && result.assets?.[0]?.uri) {
                const asset = result.assets[0];
                const durationMs =
                    typeof asset.duration === 'number' && asset.duration > 0 ? asset.duration : undefined;
                navigation.navigate('WardrobeVideo', {
                    videoUri: asset.uri,
                    ...(durationMs ? { durationMs } : {}),
                });
            }
        } catch (error) {
            console.error('Failed to pick video from gallery:', error);
            Alert.alert(t('common.error'), t('wardrobeVideo.selectVideoError'));
        }
    };

    const handleUploadChoice = () => {
        void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light).catch(() => {});
        setShowUploadSheet(true);
    };

    const confirmDelete = (item: ClothingItem) => {
        Alert.alert(
            t('myCloset.deleteItem'),
            t('myCloset.deleteItemConfirmation'),
            [
                { text: t('common.cancel'), style: "cancel" },
                {
                    text: t('common.delete'),
                    style: "destructive",
                    onPress: () => deleteItem(item)
                }
            ]
        );
    };

    const deleteItem = async (item: ClothingItem) => {
        const idToDelete = item._id || item.id;
        if (!idToDelete) return;

        const donePerf = perfAction('MyCloset:deleteItem');
        try {
            await useWardrobeStore.getState().removeItem(idToDelete);
            donePerf();
            Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
        } catch (error) {
            donePerf();
            console.error('Failed to delete item:', error);
            Alert.alert(t('common.error'), t('myCloset.failedDeleteItem'));
        }
    };

    // Load wardrobe items
    const loadItems = useCallback((silent = false, force = false) => {
        if (!user) {
            setLoading(false);
            return;
        }

        const donePerf = perfAction('MyCloset:loadItems');
        perfMark('MyClosetScreen:load'); // Reset per-load mark for accurate tab-switch timing
        if (!silent) setLoading(true);

        // Safety: never leave the spinner up forever — if the network hangs,
        // fall back to whatever is in the store / local storage.
        const safetyTimer = setTimeout(() => {
            setLoading((prev) => {
                if (prev) {
                    const fallback = useWardrobeStore.getState().items;
                    if (fallback.length > 0 && !hasItemsRef.current) {
                        // Store filled while we waited — the sync effect will
                        // paint it; just drop the spinner.
                    }
                }
                return false;
            });
        }, 12000);

        // Rehydrate/Fetch wardrobe items in background so navigation transitions are instant (<0.05s)
        useWardrobeStore.getState().rehydrateFromCloud(force)
            .then(() => {
                clearTimeout(safetyTimer);
                donePerf();
                perfMeasure('MyClosetScreen:load');
                perfScreenReady('Closet');
                setLoading(false);
            })
            .catch(async (error) => {
                clearTimeout(safetyTimer);
                donePerf();
                console.error('Failed to load wardrobe:', error);
                // local storage fallback
                try {
                    const localItems = await AsyncStorage.getItem('myWardrobeItems');
                    if (localItems) {
                        setItems(JSON.parse(localItems));
                    }
                } catch (e) {
                    console.error('Failed to read local fallback items:', e);
                }
                setLoading(false);
            });
    }, [user]);

    // First-mount fallback: if the store is still empty (cold start before
    // RootNavigator's rehydrate finishes), trigger a load even if the focus
    // effect above was skipped. Without this + the TTL fix, `loading` stayed
    // true forever and the page showed only a spinner.
    useEffect(() => {
        if (useWardrobeStore.getState().items.length === 0) {
            lastClosetFetchRef.current = Date.now();
            loadItems(false, false);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    useFocusEffect(
        useCallback(() => {
            const now = Date.now();
            if (now - lastClosetFetchRef.current > CLOSET_REFRESH_TTL_MS) {
                lastClosetFetchRef.current = now;
                // Pass silent=true when items are already visible — no spinner flash.
                // Read items.length from the ref to avoid recreating this callback
                // every time items change (which would reset the TTL guard on each load).
                loadItems(hasItemsRef.current, false);
            }
        // Intentionally omit items.length — reading it here would cause the
        // callback to recreate on every load, defeating the 60s TTL guard.
        // eslint-disable-next-line react-hooks/exhaustive-deps
        }, [loadItems])
    );

    // Debounce searchQuery by 200ms so regex-based keyword matching does not
    // execute on every keystroke — the TextInput still updates immediately.
    useEffect(() => {
        const timer = setTimeout(() => {
            setDebouncedSearchQuery(searchQuery);
        }, 200);
        return () => clearTimeout(timer);
    }, [searchQuery]);

    // Filter items — single pass over the wardrobe. Previously this copied
    // the array, ran a full category-filter pass, then a full search pass
    // (each with per-item toLowerCase/regex), doubling first-mount work.
    useEffect(() => {
        const query = debouncedSearchQuery.trim().toLowerCase();
        const hasQuery = query.length > 0;
        const activeCategory = viewMode === 'clothes' ? selectedCategory : 'all';

        if (activeCategory === 'all' && !hasQuery) {
            // Fast path: no filtering needed — reuse the reference so FlatList
            // doesn't re-render rows on unrelated state changes.
            setFilteredItems(items);
            return;
        }

        const result = items.filter((item) => {
            if (activeCategory !== 'all') {
                if (activeCategory === 'favorite') {
                    if (!item.isFavorite) return false;
                } else {
                    const cat = (item.category || '').toLowerCase();
                    const type = (item.type || item.itemType || '').toLowerCase();

                    switch (activeCategory) {
                        case 'tops':
                            if (cat !== 'tops' && cat !== 'top' &&
                                !CATEGORY_REGEXES.tops.test(cat) && !CATEGORY_REGEXES.tops.test(type)) return false;
                            break;
                        case 'bottoms':
                            if (cat !== 'bottoms' && cat !== 'bottom' &&
                                !CATEGORY_REGEXES.bottoms.test(cat) && !CATEGORY_REGEXES.bottoms.test(type)) return false;
                            break;
                        case 'shoes':
                            if (cat !== 'shoes' && cat !== 'shoe' &&
                                !CATEGORY_REGEXES.shoes.test(cat) && !CATEGORY_REGEXES.shoes.test(type)) return false;
                            break;
                        case 'accessories':
                            if (cat !== 'accessories' && cat !== 'accessory' &&
                                !CATEGORY_REGEXES.accessories.test(cat) && !CATEGORY_REGEXES.accessories.test(type)) return false;
                            break;
                        default:
                            if (cat !== activeCategory && type !== activeCategory) return false;
                            break;
                    }
                }
            }

            if (hasQuery) {
                const nameMatch = (item.type || item.itemType || item.category || '').toLowerCase().includes(query);
                const colorMatch = (item.color || '').toLowerCase().includes(query);
                const descMatch = (item.description || '').toLowerCase().includes(query);
                if (!nameMatch && !colorMatch && !descMatch) return false;
            }

            return true;
        });

        setFilteredItems(result);
    }, [items, selectedCategory, viewMode, debouncedSearchQuery]);


    return (
        <View style={styles.container}>
            <LinearGradient
                colors={['#F6FAFF', '#EEF4FF', '#FFFFFF']}
                style={StyleSheet.absoluteFill}
                pointerEvents="none"
            />
            <View pointerEvents="none" style={styles.backgroundOrbTop} />
            <View pointerEvents="none" style={styles.backgroundOrbBottom} />
            <SafeAreaView style={styles.safeArea} edges={['top', 'left', 'right']}>
                {/* Header */}
                <View style={styles.headerContainer}>
                    {isSearching ? (
                        <View style={styles.searchBarContainer}>
                            <Ionicons name="search" size={20} color={colors.text.secondary} />
                            <TextInput
                                ref={searchInputRef}
                                style={styles.searchBarInput}
                                placeholder={t('myCloset.searchCloset')}
                                value={searchQuery}
                                onChangeText={setSearchQuery}
                                autoFocus
                                returnKeyType="search"
                                testID="searchInput"
                                // Keyboard search button dismisses — previously a
                                // no-op, trapping users behind the keyboard.
                                onSubmitEditing={dismissSearchKeyboard}
                            />
                            <TouchableOpacity onPress={() => { dismissSearchKeyboard(); setIsSearching(false); setSearchQuery(''); }}>
                                <Ionicons name="close-circle" size={18} color={colors.text.tertiary} />
                            </TouchableOpacity>
                        </View>
                    ) : (
                        <View style={styles.headerContent}>
                            <View style={styles.headerLeft}>
                                {items.length > 0 && (
                                    <TouchableOpacity
                                        style={styles.headerIconButton}
                                        onPress={() => setIsSearching(true)}
                                        testID="searchButton"
                                        accessibilityLabel={t('myCloset.searchCloset')}
                                        accessibilityRole="button"
                                    >
                                        <Ionicons name="search" size={22} color={colors.text.secondary} />
                                    </TouchableOpacity>
                                )}
                            </View>

                            <View style={styles.headerCenter}>
                                <ScaledText style={styles.headerTitle} accessibilityRole="header">{t('wardrobe.title')}</ScaledText>
                            </View>

                            <View style={styles.headerRight}>
                                {items.length > 0 && (
                    <TouchableOpacity
                        style={styles.headerUploadButton}
                        onPress={handleUploadChoice}
                        testID="uploadButton"
                        accessibilityLabel={t('myCloset.uploadClothing')}
                        accessibilityRole="button"
                    >
                        <Ionicons name="add" size={18} color="#0A1931" />
                        <ScaledText style={styles.headerUploadText}>{t('wardrobe.upload')}</ScaledText>
                    </TouchableOpacity>
                                )}
                            </View>
                        </View>
                    )}
                </View>

                {/* Trial banner — countdown during trial, non-blocking upsell after expiry */}
                <TrialCountdownBanner />
                <WardrobeCapacityNotice />

                {/* Small wardrobe informational banner */}
                {items.length > 0 && items.length < 2 && (
                    <View style={styles.smallWardrobeBanner}>
                        <Ionicons name="information-circle-outline" size={16} color="#007AFF" />
                        <ScaledText style={styles.smallWardrobeBannerText}>
                            Add more items to improve outfit quality. Missing slots will be filled with shop suggestions.
                        </ScaledText>
                    </View>
                )}

                {/* Segmented Control */}
                <View style={styles.segmentContainer}>
                    <View style={styles.segmentBackground}>
                        <TouchableOpacity
                            style={[styles.segmentButton, viewMode === 'clothes' && styles.segmentButtonActive]}
                            onPress={() => {
                                Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                setViewMode('clothes');
                            }}
                            testID="clothesTab"
                            accessibilityLabel={t('wardrobe.clothes')}
                            accessibilityRole="tab"
                            accessibilityState={{ selected: viewMode === 'clothes' }}
                        >
                            <ScaledText style={[styles.segmentText, viewMode === 'clothes' && styles.segmentTextActive]}>{t('wardrobe.clothes')}</ScaledText>
                        </TouchableOpacity>
                        <TouchableOpacity
                            style={[styles.segmentButton, viewMode === 'collections' && styles.segmentButtonActive]}
                            onPress={() => {
                                Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                setViewMode('collections');
                            }}
                            testID="collectionsTab"
                            accessibilityLabel={t('wardrobe.collections')}
                            accessibilityRole="tab"
                            accessibilityState={{ selected: viewMode === 'collections' }}
                        >
                            <ScaledText style={[styles.segmentText, viewMode === 'collections' && styles.segmentTextActive]}>{t('wardrobe.collections')}</ScaledText>
                        </TouchableOpacity>
                    </View>
                </View>

                {/* Filter Chips */}
                {viewMode === 'clothes' && (
                    <View style={styles.filterContainer} testID="filterContainer">
                        <ScrollView
                            horizontal
                            showsHorizontalScrollIndicator={false}
                            contentContainerStyle={styles.filterContentRaw}
                        >
                            {CATEGORIES.map((cat) => (
                                <FilterChip
                                    key={cat.id}
                                    label={cat.label}
                                    enText={t(`closet.${cat.id}`, { lng: 'en' })}
                                    isSelected={selectedCategory === cat.id}
                                    onPress={() => setSelectedCategory(cat.id)}
                                />
                            ))}
                        </ScrollView>
                    </View>
                )}

                {/* Content */}
                {viewMode === 'collections' ? (
                    savedOutfits.length > 0 ? (
                        <>
                            <ScrollView
                                horizontal
                                style={styles.collectionFilterScroll}
                                showsHorizontalScrollIndicator={false}
                                contentContainerStyle={styles.collectionFilterRaw}
                            >
                                <FilterChip
                                    label={t('closet.all')}
                                    enText={t('closet.all', { lng: 'en' })}
                                    isSelected={selectedCollectionFilter === 'all'}
                                    onPress={() => setSelectedCollectionFilter('all')}
                                />
                                <FilterChip
                                    label={t('inspo.saved', 'Saved')}
                                    enText="Saved"
                                    isSelected={selectedCollectionFilter === 'saved'}
                                    onPress={() => setSelectedCollectionFilter('saved')}
                                />
                                {['casual', 'work', 'formal', 'sport', 'date', 'travel'].map((cat) => (
                                    <FilterChip
                                        key={cat}
                                        label={t(`outfitMaker.${cat}`, cat)}
                                        enText={cat}
                                        isSelected={selectedCollectionFilter === cat}
                                        onPress={() => setSelectedCollectionFilter(cat)}
                                    />
                                ))}
                            </ScrollView>
                            <FlatList
                                data={visibleSavedOutfits}
                                keyExtractor={collectionKeyExtractor}
                                numColumns={2}
                                contentContainerStyle={styles.scrollContent}
                                showsVerticalScrollIndicator={false}
                                // Dragging the grid dismisses the search keyboard
                                // (iOS standard behavior — previously trapped).
                                keyboardDismissMode="on-drag"
                                removeClippedSubviews={Platform.OS === 'android'}
                                maxToRenderPerBatch={6}
                                updateCellsBatchingPeriod={50}
                                initialNumToRender={6}
                                windowSize={5}
                                getItemLayout={collectionGetItemLayout}
                                renderItem={renderCollectionItem}
                                ListFooterComponent={listFooterElement}
                            />
                        </>
                    ) : (
                        <View style={styles.emptyStateContainer}>
                            <View style={styles.collectionsIconWrap}>
                                <Ionicons name="albums-outline" size={56} color={colors.text.tertiary} />
                            </View>
                            <ScaledText style={styles.emptyTitle}>{t('wardrobe.noCollections')}</ScaledText>
                            <ScaledText style={styles.emptySubtitle}>
                                Like outfits from your daily suggestions and they will appear here.
                            </ScaledText>
                    <TouchableOpacity
                        style={styles.emptyButton}
                        onPress={() => navigation.navigate('AIOutfit', { source: 'wardrobe' })}
                        testID="createFirstLookButton"
                        accessibilityLabel={t('myCloset.createFirstCollection')}
                        accessibilityRole="button"
                    >
                        <ScaledText style={styles.emptyButtonText}>{t('wardrobe.createFirstLook')}</ScaledText>
                    </TouchableOpacity>
                        </View>
                    )
                ) : loading ? (
                    <View style={styles.loadingContainer}>
                        <ActivityIndicator size="small" color={colors.text.primary} />
                    </View>
                ) : items.length === 0 ? (
                    <View style={styles.emptyStateContainer}>
                        <View style={styles.videoContainer}>
                            <ClosetVideoPlayer />
                        </View>
                        <ScaledText style={styles.emptyTitle}>{t('wardrobe.emptyCloset')}</ScaledText>
                        <ScaledText style={styles.emptySubtitle}>{t('wardrobe.emptyClosetSubtitle')}</ScaledText>

                    <TouchableOpacity
                        style={styles.emptyButton}
                        onPress={handleUploadChoice}
                        testID="scanWardrobeButton"
                        accessibilityLabel={t('myCloset.scanWardrobe')}
                        accessibilityRole="button"
                    >
                        <ScaledText style={styles.emptyButtonText}>{t('wardrobe.scanWardrobe')}</ScaledText>
                    </TouchableOpacity>
                    </View>
                ) : (
                    <FlatList
                        data={filteredItems}
                        keyExtractor={gridKeyExtractor}
                        numColumns={2}
                        contentContainerStyle={styles.scrollContent}
                        showsVerticalScrollIndicator={false}
                        // Dragging the grid dismisses the search keyboard
                        // (iOS standard behavior — previously trapped).
                        keyboardDismissMode="on-drag"
                        // removeClippedSubviews on iOS unmounts cells during
                        // fast scroll → blank flashes. Android-only.
                        removeClippedSubviews={Platform.OS === 'android'}
                        maxToRenderPerBatch={8}
                        updateCellsBatchingPeriod={50}
                        initialNumToRender={8}
                        windowSize={5}
                        getItemLayout={gridGetItemLayout}
                        renderItem={renderGridItem}
                        ListFooterComponent={listFooterElement}
                    />
                )}

            </SafeAreaView>

            {isUploadingOverlay && (
                <Animated.View entering={FadeIn.duration(300)} style={StyleSheet.absoluteFill}>
                    <BlurView intensity={70} tint="light" style={styles.overlayBlur}>
                        <LiquidGlassSpinner />
                        <Animated.Text entering={FadeInUp.delay(200)} style={styles.overlayTitle}>
                            AI Studio
                        </Animated.Text>
                        <Animated.Text entering={FadeInUp.delay(300)} style={styles.overlaySubtitle}>
                            {uploadStatusMsg}
                        </Animated.Text>
                    </BlurView>
                </Animated.View>
            )}

            {/* ── Outfit detail — Profile-style Saved Looks preview ─────────── */}
            {selectedOutfit ? (
                <Modal transparent animationType="fade" visible onRequestClose={() => setSelectedOutfit(null)}>
                    <View style={styles.previewOverlay}>
                        <Pressable style={StyleSheet.absoluteFill} onPress={() => setSelectedOutfit(null)} />

                        <Animated.View entering={FadeIn.duration(220)} style={styles.previewShell}>
                            <View style={styles.previewCard}>
                                <View style={styles.previewHeader}>
                                    <View style={styles.previewHeaderText}>
                                        <ScaledText style={styles.previewTitle} numberOfLines={1}>
                                            {typeof selectedOutfit.occasion === 'string' && selectedOutfit.occasion.length > 0
                                                ? selectedOutfit.occasion
                                                : t('wardrobe.collections')}
                                        </ScaledText>
                                        {selectedOutfit.createdAt ? (
                                            <ScaledText style={styles.previewDate} numberOfLines={1}>
                                                {selectedOutfit.createdAt.split('T')[0]}
                                            </ScaledText>
                                        ) : null}
                                    </View>
                                    <TouchableOpacity
                                        style={styles.previewClose}
                                        onPress={() => setSelectedOutfit(null)}
                                        accessibilityRole="button"
                                        accessibilityLabel={t('common.close')}
                                    >
                                        <Ionicons name="close" size={16} color="#0A1931" />
                                    </TouchableOpacity>
                                </View>

                                <View style={styles.previewCollage}>
                                    <OutfitCollagePreview
                                        items={selectedCollage}
                                        backgroundColor="#F4F6FA"
                                        placeholderIconColor="rgba(15,23,42,0.22)"
                                        placeholderIconSize={38}
                                        footerInset={16}
                                    />
                                </View>

                                {selectedCollage.length > 1 ? (
                                    <View style={styles.previewPiecesWrap}>
                                        <ScaledText style={styles.previewPiecesTitle}>
                                            {t('profile.inThisLook')}
                                        </ScaledText>
                                        <ScrollView
                                            horizontal
                                            showsHorizontalScrollIndicator={false}
                                            contentContainerStyle={styles.previewPiecesRow}
                                        >
                                            {selectedCollage.map((piece, index) => {
                                                const target = selectedTargets[index];
                                                const isWardrobe = !!target && target.kind === 'wardrobe';
                                                const pieceId = String((piece as { id?: unknown }).id ?? '');
                                                const navigable = pieceId.length > 0;
                                                return (
                                                    <TouchableOpacity
                                                        key={String(piece.id ?? index)}
                                                        style={styles.previewPiece}
                                                        activeOpacity={navigable ? 0.7 : 1}
                                                        disabled={!navigable}
                                                        onPress={() => handleSelectedPiecePress(index)}
                                                        accessibilityRole="button"
                                                        accessibilityLabel={humanizePieceLabel(piece, index)}
                                                    >
                                                        <View style={styles.previewPieceThumb}>
                                                            {typeof piece.image === 'number' ? (
                                                                <Image
                                                                    source={piece.image}
                                                                    style={styles.previewPieceImage}
                                                                    contentFit="contain"
                                                                    cachePolicy="memory-disk"
                                                                    allowDownscaling
                                                                />
                                                            ) : (
                                                                <Image
                                                                    source={{ uri: getMiniImageUrl(piece.image as string) || (piece.image as string) }}
                                                                    style={styles.previewPieceImage}
                                                                    contentFit="contain"
                                                                    cachePolicy="memory-disk"
                                                                    allowDownscaling
                                                                    recyclingKey={typeof piece.image === 'string' ? piece.image : undefined}
                                                                />
                                                            )}
                                                            {navigable ? (
                                                                <View style={styles.previewPieceGo}>
                                                                    <Ionicons
                                                                        name={isWardrobe ? 'shirt-outline' : 'bag-outline'}
                                                                        size={10}
                                                                        color="#FFFFFF"
                                                                    />
                                                                </View>
                                                            ) : null}
                                                        </View>
                                                        <ScaledText style={styles.previewPieceLabel} numberOfLines={1}>
                                                            {humanizePieceLabel(piece, index)}
                                                        </ScaledText>
                                                    </TouchableOpacity>
                                                );
                                            })}
                                        </ScrollView>
                                    </View>
                                ) : null}

                                <View style={styles.previewActions}>
                                    <WearLogButton
                                        variant="compact"
                                        testID="closetOutfitPreviewWearLog"
                                        itemIds={selectedOutfit.itemIds}
                                        outfitId={selectedOutfit.id}
                                        occasion={selectedOutfit.occasion}
                                    />
                                    <TouchableOpacity
                                        style={[styles.previewActionButton, styles.previewUnsaveButton]}
                                        onPress={handleUnsaveSelectedOutfit}
                                        activeOpacity={0.85}
                                        accessibilityRole="button"
                                        accessibilityLabel={t('common.remove')}
                                    >
                                        <Ionicons name="heart-dislike-outline" size={15} color="#E05C5C" />
                                        <ScaledText style={styles.previewUnsaveText}>{t('common.remove')}</ScaledText>
                                    </TouchableOpacity>
                                    <TouchableOpacity
                                        style={[styles.previewActionButton, styles.previewCloseButton]}
                                        onPress={() => setSelectedOutfit(null)}
                                        activeOpacity={0.85}
                                        accessibilityRole="button"
                                        accessibilityLabel={t('common.close')}
                                    >
                                        <ScaledText style={styles.previewCloseText}>{t('common.close')}</ScaledText>
                                    </TouchableOpacity>
                                </View>
                            </View>
                        </Animated.View>
                    </View>
                </Modal>
            ) : null}

            {/* ── Add to Closet bottom sheet (prioritizes video scan) ──────── */}
            <Modal
                visible={showUploadSheet}
                transparent
                animationType="fade"
                onRequestClose={() => setShowUploadSheet(false)}
            >
                <View style={styles.addSheetOverlay}>
                    <Pressable
                        style={StyleSheet.absoluteFill}
                        onPress={() => setShowUploadSheet(false)}
                        accessibilityRole="button"
                        accessibilityLabel={t('common.cancel')}
                    />
                    <Animated.View entering={FadeInUp.duration(200)} style={styles.addSheetCard}>
                        <View style={styles.addSheetHandle} />
                        <ScaledText style={styles.addSheetTitle}>
                            {t('myCloset.addToCloset', { defaultValue: 'Add to Closet' })}
                        </ScaledText>
                        <ScaledText style={styles.addSheetSubtitle}>
                            {t('myCloset.addSheetSubtitle', {
                                defaultValue: 'Video scans multiple pieces at once — fastest way to fill your closet.',
                            })}
                        </ScaledText>

                        <View style={styles.addSheetOptions}>
                            <TouchableOpacity
                                testID="closetAddRecordVideo"
                                style={[styles.addSheetOption, styles.addSheetOptionPrimary]}
                                activeOpacity={0.86}
                                accessibilityRole="button"
                                onPress={() => {
                                    setShowUploadSheet(false);
                                    navigation.navigate('Camera', { initialMode: 'video' });
                                }}
                            >
                                <View style={[styles.addSheetIconWrap, styles.addSheetIconWrapPrimary]}>
                                    <Ionicons name="videocam-outline" size={22} color="#FFFFFF" />
                                </View>
                                <View style={styles.addSheetTextWrap}>
                                    <View style={styles.addSheetTitleRow}>
                                        <ScaledText style={[styles.addSheetOptionTitle, styles.addSheetOptionTitlePrimary]}>
                                            {t('myCloset.recordClosetVideo', { defaultValue: 'Record Closet Video' })}
                                        </ScaledText>
                                        <View style={styles.addSheetBadge}>
                                            <ScaledText style={styles.addSheetBadgeText}>
                                                {t('myCloset.recommendedBadge', { defaultValue: 'FASTEST' })}
                                            </ScaledText>
                                        </View>
                                    </View>
                                    <ScaledText style={[styles.addSheetOptionSub, styles.addSheetOptionSubPrimary]}>
                                        {t('myCloset.recordClosetVideoSub', {
                                            defaultValue: 'Pan across your hangers — AI detects multiple pieces in one scan',
                                        })}
                                    </ScaledText>
                                </View>
                                <Ionicons name="chevron-forward" size={18} color="rgba(255,255,255,0.75)" />
                            </TouchableOpacity>

                            <TouchableOpacity
                                testID="closetAddUploadVideo"
                                style={styles.addSheetOption}
                                activeOpacity={0.82}
                                accessibilityRole="button"
                                onPress={() => {
                                    setShowUploadSheet(false);
                                    void pickVideoFromGallery();
                                }}
                            >
                                <View style={styles.addSheetIconWrap}>
                                    <Ionicons name="film-outline" size={21} color="#0A1931" />
                                </View>
                                <View style={styles.addSheetTextWrap}>
                                    <ScaledText style={styles.addSheetOptionTitle}>
                                        {t('myCloset.uploadClosetVideo', { defaultValue: 'Upload Closet Video' })}
                                    </ScaledText>
                                    <ScaledText style={styles.addSheetOptionSub}>
                                        {t('myCloset.uploadClosetVideoSub', {
                                            defaultValue: 'Pick a short closet clip from your library',
                                        })}
                                    </ScaledText>
                                </View>
                                <Ionicons name="chevron-forward" size={18} color="rgba(10,25,49,0.35)" />
                            </TouchableOpacity>

                            <TouchableOpacity
                                testID="closetAddTakePhoto"
                                style={styles.addSheetOption}
                                activeOpacity={0.82}
                                accessibilityRole="button"
                                onPress={() => {
                                    setShowUploadSheet(false);
                                    void pickImage(true);
                                }}
                            >
                                <View style={styles.addSheetIconWrap}>
                                    <Ionicons name="camera-outline" size={21} color="#0A1931" />
                                </View>
                                <View style={styles.addSheetTextWrap}>
                                    <ScaledText style={styles.addSheetOptionTitle}>
                                        {t('myCloset.takePhoto', { defaultValue: 'Take Photo' })}
                                    </ScaledText>
                                    <ScaledText style={styles.addSheetOptionSub}>
                                        {t('myCloset.takePhotoSub', {
                                            defaultValue: 'Snap a single item with your camera',
                                        })}
                                    </ScaledText>
                                </View>
                                <Ionicons name="chevron-forward" size={18} color="rgba(10,25,49,0.35)" />
                            </TouchableOpacity>

                            <TouchableOpacity
                                testID="closetAddChoosePhoto"
                                style={styles.addSheetOption}
                                activeOpacity={0.82}
                                accessibilityRole="button"
                                onPress={() => {
                                    setShowUploadSheet(false);
                                    void pickImage(false);
                                }}
                            >
                                <View style={styles.addSheetIconWrap}>
                                    <Ionicons name="images-outline" size={21} color="#0A1931" />
                                </View>
                                <View style={styles.addSheetTextWrap}>
                                    <ScaledText style={styles.addSheetOptionTitle}>
                                        {t('myCloset.choosePhotoLibrary', { defaultValue: 'Choose Photo from Library' })}
                                    </ScaledText>
                                    <ScaledText style={styles.addSheetOptionSub}>
                                        {t('myCloset.choosePhotoLibrarySub', {
                                            defaultValue: 'Import one clothing photo from your device',
                                        })}
                                    </ScaledText>
                                </View>
                                <Ionicons name="chevron-forward" size={18} color="rgba(10,25,49,0.35)" />
                            </TouchableOpacity>
                        </View>

                        <TouchableOpacity
                            testID="closetAddCancel"
                            style={styles.addSheetCancelButton}
                            activeOpacity={0.8}
                            accessibilityRole="button"
                            onPress={() => setShowUploadSheet(false)}
                        >
                            <ScaledText style={styles.addSheetCancelText}>{t('common.cancel')}</ScaledText>
                        </TouchableOpacity>
                    </Animated.View>
                </View>
            </Modal>

            {/* Generation Progress Overlay — removed: now handled by AIOutfit screen */}

            {/* Outfit Result Sheet — removed: now handled by AIOutfit screen */}

            {/* Error state — removed: now handled by AIOutfit screen */}
        </View >
    );
};

const styles = StyleSheet.create({
    container: {
        flex: 1,
        backgroundColor: '#FFFFFF',
    },
    backgroundOrbTop: {
        position: 'absolute',
        top: -100,
        right: -80,
        width: 280,
        height: 280,
        borderRadius: 140,
        backgroundColor: 'rgba(188, 210, 245, 0.42)',
    },
    backgroundOrbBottom: {
        position: 'absolute',
        left: -120,
        bottom: 120,
        width: 300,
        height: 300,
        borderRadius: 150,
        backgroundColor: 'rgba(216, 229, 252, 0.34)',
    },
    safeArea: {
        flex: 1,
    },

    // Header
    headerContainer: {
        backgroundColor: 'transparent',
        marginTop: -5,
        paddingBottom: 10,
    },
    headerContent: {
        minHeight: 52,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingHorizontal: 16,
    },
    headerLeft: {
        flex: 1,
        alignItems: 'flex-start',
    },
    headerCenter: {
        flex: 2,
        alignItems: 'center',
        justifyContent: 'center',
    },
    headerRight: {
        flex: 1,
        alignItems: 'flex-end',
    },
    headerTitle: {
        fontSize: 18,
        fontWeight: '700',
        color: '#0A1931',
        letterSpacing: 0.3,
    },
    headerIconButton: {
        width: 44,
        height: 44,
        alignItems: 'center',
        justifyContent: 'center',
        borderRadius: 22,
        backgroundColor: 'rgba(255,255,255,0.82)',
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.08)',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 6 },
        shadowOpacity: 0.06,
        shadowRadius: 12,
        elevation: 3,
    },
    headerUploadButton: {
        flexDirection: 'row',
        alignItems: 'center',
        backgroundColor: 'rgba(255,255,255,0.84)',
        paddingHorizontal: 14,
        paddingVertical: 9,
        borderRadius: 18,
        marginRight: 2,
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.08)',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 6 },
        shadowOpacity: 0.06,
        shadowRadius: 12,
        elevation: 3,
    },
    headerUploadText: {
        fontSize: 11,
        fontWeight: '600',
        color: '#0A1931',
        marginLeft: 2,
    },
    searchBarContainer: {
        flexDirection: 'row',
        alignItems: 'center',
        backgroundColor: 'rgba(255,255,255,0.88)',
        borderRadius: 18,
        paddingHorizontal: 14,
        paddingVertical: 10,
        marginHorizontal: 16,
        marginVertical: 4,
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.08)',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 6 },
        shadowOpacity: 0.06,
        shadowRadius: 12,
        elevation: 3,
    },
    searchBarInput: {
        flex: 1,
        marginLeft: 8,
        fontSize: 16,
        color: '#000',
    },

    // Segmented Control
    segmentContainer: {
        alignItems: 'center',
        paddingTop: 0,
        paddingBottom: 14,
        backgroundColor: 'transparent',
    },
    segmentBackground: {
        flexDirection: 'row',
        backgroundColor: 'rgba(255,255,255,0.84)',
        borderRadius: 26,
        padding: 4,
        width: 300,
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.08)',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 8 },
        shadowOpacity: 0.06,
        shadowRadius: 16,
        elevation: 4,
    },
    segmentButton: {
        flex: 1,
        paddingVertical: 10,
        alignItems: 'center',
        justifyContent: 'center',
        borderRadius: 20,
    },
    segmentButtonActive: {
        backgroundColor: '#FFFFFF',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 4 },
        shadowOpacity: 0.08,
        shadowRadius: 10,
        elevation: 2,
    },
    segmentText: {
        fontSize: 15,
        fontWeight: '500',
        color: '#8E8E93',
    },
    segmentTextActive: {
        color: '#0A1931',
        fontWeight: '600',
    },

    // Filters — minHeight + centered content guarantees the 15px label
    // is never clipped vertically inside the horizontal ScrollView, even
    // with large Dynamic Type or long translations.
    filterContainer: {
        marginBottom: 18,
    },
    filterContentRaw: {
        paddingHorizontal: 16,
        paddingRight: 8,
        paddingVertical: 4,
        alignItems: 'center',
    },
    collectionFilterScroll: {
        flexGrow: 0,
        flexShrink: 0,
    },
    collectionFilterRaw: {
        paddingHorizontal: 16,
        paddingRight: 8,
        paddingTop: 4,
        paddingBottom: 12,
        alignItems: 'center',
    },
    filterChip: {
        minHeight: 40,
        justifyContent: 'center',
        alignItems: 'center',
        paddingVertical: 10,
        paddingHorizontal: 20,
        borderRadius: 20,
        marginRight: 8,
        flexShrink: 0,
        backgroundColor: 'rgba(255,255,255,0.86)',
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.08)',
    },
    filterChipSelected: {
        backgroundColor: '#173A65',
        borderColor: '#173A65',
    },
    filterChipUnselected: {
        backgroundColor: 'rgba(255,255,255,0.86)',
    },
    filterChipText: {
        fontSize: 15,
        lineHeight: 20,
        fontWeight: '500',
        textAlign: 'center',
        textAlignVertical: 'center',
        includeFontPadding: false,
    },
    filterChipTextSelected: {
        color: '#FFFFFF',
    },
    filterChipTextUnselected: {
        color: '#3C3C43',
    },

    // Grid
    scrollContent: {
        paddingHorizontal: 16,
        paddingBottom: 100,
        flexGrow: 1,
    },
    loadingContainer: {
        paddingTop: 50,
        alignItems: 'center',
    },
    grid: {
        flexDirection: 'row',
        flexWrap: 'wrap',
        marginHorizontal: -6, // Account for item padding
    },
    gridItemContainer: {
        width: '50%', // 2 columns
        padding: 6,
    },
    gridItem: {
        backgroundColor: 'rgba(255,255,255,0.92)',
        borderRadius: 22,
        overflow: 'hidden',
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.06)',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 6 },
        shadowOpacity: 0.05,
        shadowRadius: 12,
        elevation: 3,
    },
    gridItemAnchorSelected: {
        borderWidth: 2,
        borderColor: '#007AFF',
    },
    imageContainer: {
        aspectRatio: 3 / 4, // Portrait ratio for clothes
        backgroundColor: '#F9FBFF',
        alignItems: 'center',
        justifyContent: 'center',
    },
    itemImage: {
        width: '100%',
        height: '100%',
    },
    itemPlaceholder: {
        alignItems: 'center',
        justifyContent: 'center',
    },

    // Empty State
    emptyStateContainer: {
        flex: 1,
        alignItems: 'center',
        justifyContent: 'flex-start',
        paddingTop: 60,
        marginHorizontal: 16,
        marginTop: 4,
        paddingHorizontal: 20,
        paddingBottom: 24,
        borderRadius: 30,
        backgroundColor: 'rgba(255,255,255,0.88)',
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.72)',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 10 },
        shadowOpacity: 0.08,
        shadowRadius: 20,
        elevation: 6,
    },
    collectionsIconWrap: {
        width: 100,
        height: 100,
        borderRadius: 50,
        backgroundColor: '#F4F8FF',
        alignItems: 'center',
        justifyContent: 'center',
        marginBottom: 20,
    },
    outfitCard: {
        flex: 1,
        margin: 6,
        borderRadius: 22,
        overflow: 'hidden',
        backgroundColor: 'rgba(255,255,255,0.92)',
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.06)',
        aspectRatio: 0.8,
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 6 },
        shadowOpacity: 0.06,
        shadowRadius: 14,
        elevation: 3,
    },
    outfitCardOverlay: {
        position: 'absolute',
        bottom: 0,
        left: 0,
        right: 0,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingHorizontal: 12,
        paddingVertical: 10,
        backgroundColor: 'rgba(255,255,255,0.88)',
        borderTopWidth: 1,
        borderTopColor: 'rgba(24,58,103,0.06)',
    },
    outfitCardOccasion: {
        fontSize: 13,
        fontWeight: '600',
        color: '#1C1C1E',
        textTransform: 'capitalize',
        flex: 1,
        marginRight: 6,
    },
    videoContainer: {
        width: 250,
        height: 250,
        marginBottom: 20,
    },
    video: {
        width: '100%',
        height: '100%',
    },
    emptyTitle: {
        fontSize: 20,
        fontWeight: '600',
        color: '#0A1931',
        marginBottom: 8,
    },
    emptySubtitle: {
        fontSize: 15,
        color: '#8E8E93',
        textAlign: 'center',
        maxWidth: 260,
        marginBottom: 24,
    },
    emptyButton: {
        backgroundColor: '#173A65',
        paddingVertical: 14,
        paddingHorizontal: 32,
        borderRadius: 30,
    },
    emptyButtonText: {
        color: '#FFF',
        fontSize: 16,
        fontWeight: '600',
    },
    // Overlay logic
    overlayBlur: {
        flex: 1,
        alignItems: 'center',
        justifyContent: 'center',
        paddingHorizontal: 40,
    },
    overlayTitle: {
        fontSize: 24,
        fontWeight: '700',
        color: GLASS.textPrimary,
        marginBottom: 8,
    },
    overlaySubtitle: {
        fontSize: 16,
        color: GLASS.textSecondary,
        textAlign: 'center',
        lineHeight: 22,
    },
    spinnerContainer: {
        width: 110,
        height: 110,
        alignItems: 'center',
        justifyContent: 'center',
        marginBottom: 28,
    },
    spinnerGlow: {
        position: 'absolute',
        width: 110,
        height: 110,
        borderRadius: 55,
        backgroundColor: GLASS.accentGlow,
    },
    spinnerRing: {
        position: 'absolute',
        width: 100,
        height: 100,
        borderRadius: 50,
        overflow: 'hidden',
    },
    spinnerRingGradient: {
        flex: 1,
        borderRadius: 50,
        borderWidth: 2.5,
        borderColor: 'transparent',
    },
    spinnerInner: {
        width: 72,
        height: 72,
        borderRadius: 36,
        overflow: 'hidden',
        alignItems: 'center',
        justifyContent: 'center',
        borderWidth: 0.5,
        borderColor: GLASS.border,
        backgroundColor: GLASS.bg,
    },

    // Small wardrobe informational banner
    smallWardrobeBanner: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 8,
        marginHorizontal: 16,
        marginBottom: 10,
        paddingHorizontal: 14,
        paddingVertical: 10,
        borderRadius: 14,
        backgroundColor: 'rgba(0, 122, 255, 0.08)',
        borderWidth: 1,
        borderColor: 'rgba(0, 122, 255, 0.2)',
    },
    smallWardrobeBannerText: {
        flex: 1,
        fontSize: 13,
        color: '#007AFF',
        lineHeight: 18,
    },

    // Error overlay
    errorOverlay: {
        ...StyleSheet.absoluteFill,
        backgroundColor: 'rgba(0, 0, 0, 0.55)',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 998,
        paddingHorizontal: 24,
    },
    errorCard: {
        backgroundColor: '#FFFFFF',
        borderRadius: 20,
        padding: 24,
        alignItems: 'center',
        width: '100%',
        maxWidth: 340,
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 8 },
        shadowOpacity: 0.15,
        shadowRadius: 20,
        elevation: 10,
    },
    errorTitle: {
        fontSize: 17,
        fontWeight: '700',
        color: '#1C1C1E',
        marginTop: 12,
        marginBottom: 6,
    },
    errorMessage: {
        fontSize: 14,
        color: '#6B7280',
        textAlign: 'center',
        lineHeight: 20,
        marginBottom: 20,
    },
    errorButtonRow: {
        flexDirection: 'row',
        gap: 12,
        width: '100%',
    },
    errorTryAgainButton: {
        flex: 1,
        backgroundColor: '#007AFF',
        paddingVertical: 13,
        borderRadius: 14,
        alignItems: 'center',
        minHeight: 44,
        justifyContent: 'center',
    },
    errorTryAgainText: {
        color: '#FFFFFF',
        fontSize: 15,
        fontWeight: '600',
    },
    errorDismissButton: {
        flex: 1,
        backgroundColor: 'rgba(0,0,0,0.06)',
        paddingVertical: 13,
        borderRadius: 14,
        alignItems: 'center',
        minHeight: 44,
        justifyContent: 'center',
    },
    errorDismissText: {
        color: '#1C1C1E',
        fontSize: 15,
        fontWeight: '500',
    },

    // Outfit detail modal — mirrors ProfileScreen Saved Looks preview
    previewOverlay: {
        flex: 1,
        justifyContent: 'center',
        paddingHorizontal: 20,
        backgroundColor: 'rgba(5, 7, 15, 0.58)',
    },
    previewShell: {
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 22 },
        shadowOpacity: 0.2,
        shadowRadius: 32,
        elevation: 18,
    },
    previewCard: {
        borderRadius: 30,
        overflow: 'hidden',
        backgroundColor: '#FFFFFF',
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.08)',
    },
    previewHeader: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
        paddingHorizontal: 20,
        paddingTop: 18,
        paddingBottom: 12,
    },
    previewHeaderText: {
        flex: 1,
        gap: 4,
    },
    previewTitle: {
        fontSize: 20,
        lineHeight: 26,
        fontWeight: '800',
        color: '#0A1931',
        letterSpacing: -0.4,
        textTransform: 'capitalize',
    },
    previewDate: {
        fontSize: 12,
        lineHeight: 16,
        color: 'rgba(10,25,49,0.55)',
    },
    previewClose: {
        width: 36,
        height: 36,
        borderRadius: 18,
        backgroundColor: 'rgba(10,25,49,0.06)',
        alignItems: 'center',
        justifyContent: 'center',
        flexShrink: 0,
    },
    previewCollage: {
        width: '100%',
        height: 390,
    },
    previewPiecesWrap: {
        paddingTop: 14,
    },
    previewPiecesTitle: {
        fontSize: 11,
        fontWeight: '700',
        color: 'rgba(10,25,49,0.45)',
        letterSpacing: 1.2,
        textTransform: 'uppercase',
        paddingHorizontal: 20,
        marginBottom: 10,
    },
    previewPiecesRow: {
        paddingHorizontal: 20,
        paddingBottom: 4,
        gap: 12,
    },
    previewPiece: {
        width: 76,
        alignItems: 'center',
        gap: 6,
    },
    previewPieceThumb: {
        width: 76,
        height: 76,
        borderRadius: 18,
        backgroundColor: '#FFFFFF',
        borderWidth: 1,
        borderColor: 'rgba(10,25,49,0.08)',
        alignItems: 'center',
        justifyContent: 'center',
        overflow: 'hidden',
    },
    previewPieceGo: {
        position: 'absolute',
        right: 5,
        bottom: 5,
        width: 20,
        height: 20,
        borderRadius: 10,
        backgroundColor: '#0A1931',
        alignItems: 'center',
        justifyContent: 'center',
    },
    previewPieceImage: {
        width: 64,
        height: 64,
    },
    previewPieceLabel: {
        fontSize: 10.5,
        fontWeight: '600',
        color: 'rgba(10,25,49,0.55)',
        textAlign: 'center',
    },
    previewActions: {
        flexDirection: 'row',
        gap: 12,
        padding: 16,
    },
    previewActionButton: {
        flex: 1,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 6,
        minHeight: 46,
        borderRadius: 999,
        paddingHorizontal: 14,
    },
    previewUnsaveButton: {
        backgroundColor: 'rgba(224,92,92,0.10)',
        borderWidth: 1,
        borderColor: 'rgba(224,92,92,0.25)',
    },
    previewUnsaveText: {
        fontSize: 14,
        fontWeight: '700',
        color: '#E05C5C',
    },
    previewCloseButton: {
        backgroundColor: 'rgba(10,25,49,0.06)',
    },
    previewCloseText: {
        fontSize: 14,
        fontWeight: '600',
        color: '#0A1931',
    },

    // Add to Closet bottom sheet
    addSheetOverlay: {
        flex: 1,
        justifyContent: 'flex-end',
        backgroundColor: 'rgba(5, 7, 15, 0.56)',
    },
    addSheetCard: {
        backgroundColor: '#FFFFFF',
        borderTopLeftRadius: 28,
        borderTopRightRadius: 28,
        paddingHorizontal: 20,
        paddingTop: 10,
        paddingBottom: Platform.OS === 'ios' ? 34 : 24,
        shadowColor: '#000',
        shadowOffset: { width: 0, height: -8 },
        shadowOpacity: 0.16,
        shadowRadius: 24,
        elevation: 18,
    },
    addSheetHandle: {
        alignSelf: 'center',
        width: 40,
        height: 4,
        borderRadius: 2,
        backgroundColor: 'rgba(10,25,49,0.16)',
        marginBottom: 14,
    },
    addSheetTitle: {
        fontSize: 21,
        fontWeight: '800',
        color: '#0A1931',
        letterSpacing: -0.4,
    },
    addSheetSubtitle: {
        fontSize: 13.5,
        lineHeight: 19,
        color: 'rgba(10,25,49,0.62)',
        marginTop: 4,
        marginBottom: 16,
    },
    addSheetOptions: {
        gap: 10,
    },
    addSheetOption: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 12,
        paddingHorizontal: 14,
        paddingVertical: 13,
        borderRadius: 18,
        backgroundColor: '#F5F7FB',
        borderWidth: 1,
        borderColor: 'rgba(10,25,49,0.08)',
    },
    addSheetOptionPrimary: {
        backgroundColor: '#0A1931',
        borderColor: '#0A1931',
    },
    addSheetIconWrap: {
        width: 42,
        height: 42,
        borderRadius: 13,
        backgroundColor: '#FFFFFF',
        alignItems: 'center',
        justifyContent: 'center',
    },
    addSheetIconWrapPrimary: {
        backgroundColor: 'rgba(255,255,255,0.16)',
    },
    addSheetTextWrap: {
        flex: 1,
        gap: 2,
    },
    addSheetTitleRow: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 8,
        flexWrap: 'wrap',
    },
    addSheetOptionTitle: {
        fontSize: 15,
        fontWeight: '700',
        color: '#0A1931',
    },
    addSheetOptionTitlePrimary: {
        color: '#FFFFFF',
    },
    addSheetOptionSub: {
        fontSize: 12.5,
        lineHeight: 17,
        color: 'rgba(10,25,49,0.58)',
    },
    addSheetOptionSubPrimary: {
        color: 'rgba(255,255,255,0.78)',
    },
    addSheetBadge: {
        paddingHorizontal: 7,
        paddingVertical: 2,
        borderRadius: 999,
        backgroundColor: '#3B82F6',
    },
    addSheetBadgeText: {
        fontSize: 10,
        fontWeight: '800',
        color: '#FFFFFF',
        letterSpacing: 0.4,
    },
    addSheetCancelButton: {
        marginTop: 14,
        minHeight: 48,
        borderRadius: 999,
        backgroundColor: 'rgba(10,25,49,0.06)',
        alignItems: 'center',
        justifyContent: 'center',
    },
    addSheetCancelText: {
        fontSize: 15,
        fontWeight: '700',
        color: '#0A1931',
    },
});

export default MyClosetScreen;
