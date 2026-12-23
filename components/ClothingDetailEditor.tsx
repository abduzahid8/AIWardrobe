/**
 * ClothingDetailEditor - Post-analyzer edit screen
 * Allows users to verify and edit AI-detected clothing attributes
 */

import { acknowledgeScanReviewItem } from '../src/services/scanReviews';
import { flushWardrobePersistence } from '../store/wardrobeStore';
import React, { useState, useEffect, useRef, useCallback } from 'react';
import { View, StyleSheet, TouchableOpacity, ScrollView, StatusBar, Alert, ActivityIndicator, Modal, Pressable } from 'react-native';
import { ScaledText } from './ui/ScaledText';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import { useNavigation, useRoute } from '@react-navigation/native';
import * as Haptics from 'expo-haptics';
import useWardrobeStore from '../store/wardrobeStore';
import useAuthStore from '../store/auth';
import * as FileSystem from 'expo-file-system/legacy';
import * as ImageManipulator from 'expo-image-manipulator';
import { saveClothingEdits, saveClothingMediaUpdate } from '../src/services/clothingEditorService';
import { normalizeCategory } from '../src/utils/categoryMapper';
import { authEvents } from '../store/authEvents';
import type { Season, Occasion, ClothingItem } from '../src/types/domain';
import { ExternalAIService, type ProcessingResult } from '../src/services/externalAIService';
import {
    downloadEnhanceSourceToCache as downloadToCacheTemp,
    flushPendingItemCreateBeforeSave,
    hasPendingItemCreate,
    persistEnhancedPhotoPreview,
    prepareEnhancePhotoPayload,
} from '../src/services/enhancePhotoInput';
import { resolvePendingWardrobeImage } from '../src/services/pendingWardrobeMedia';
import { mapCategoryToType, mapColorToId } from '../src/utils/mappingUtils';
import { Image } from '../src/components/MediaImage';

interface ClothingDetailEditorProps {
    imageUri?: string;
    initialData?: {
        type?: string;
        color?: string;
        season?: string;
    };
    onSave?: (data: ClothingData) => void | Promise<void>;
    onCancel?: () => void;
}

export interface ClothingData {
    type: string;
    color: string;
    season: string;
    weather: string[];
}

// ── AI inference helpers ───────────────────────────────────────────────
const inferSeasonFromType = (type: string, material?: string | null): string => {
    const t = type.toLowerCase();
    const m = (material || '').toLowerCase();
    if (m.includes('wool') || m.includes('fur') || m.includes('fleece') || m.includes('cashmere') || m.includes('down')) return 'winter';
    if (m.includes('linen') || m.includes('silk')) return 'summer';
    if (t === 'outerwear') return 'winter';
    if (t === 'sportswear' || t === 'shoes') return 'spring';
    if (t === 'bottoms' && !m) return 'spring';
    return 'spring';
};

const inferWeatherFromType = (type: string, material?: string | null): string[] => {
    const t = type.toLowerCase();
    const m = (material || '').toLowerCase();
    if (t === 'outerwear' || m.includes('wool') || m.includes('fleece')) return ['snow', 'wind'];
    if (t === 'sportswear') return ['sun', 'wind'];
    return ['sun'];
};

const styleToOccasions = (style?: string): Occasion[] => {
    const s = (style || '').toLowerCase();
    if (s.includes('formal') || s.includes('elegant') || s.includes('business')) return ['formal', 'work'] as Occasion[];
    if (s.includes('sport')) return ['sport', 'casual'] as Occasion[];
    if (s.includes('semi_classic') || s.includes('semi-classic') || s.includes('urban')) return ['casual', 'outdoor'] as Occasion[];
    return ['casual'] as Occasion[];
};

const CLASSIFICATION_PREVIEW_MAX_EDGE = 768;

const readFullQualityImageBase64 = (uri: string): Promise<string> =>
    prepareEnhancePhotoPayload(uri);

const ClothingDetailEditor: React.FC<ClothingDetailEditorProps> = ({
    imageUri,
    initialData,
    onSave,
    onCancel,
}) => {
    const { t } = useTranslation();
    const navigation = useNavigation();
    const route = useRoute<any>();

    const TYPES = [
        { id: 'tops', label: t('clothingEditor.types.tops') },
        { id: 'bottoms', label: t('clothingEditor.types.bottoms') },
        { id: 'shoes', label: t('clothingEditor.types.shoes') },
        { id: 'accessories', label: t('clothingEditor.types.accessories') },
        { id: 'outerwear', label: t('clothingEditor.types.outerwear') },
        { id: 'sportswear', label: t('clothingEditor.types.sportswear') },
        { id: 'homewear', label: t('clothingEditor.types.homewear') },
    ];

    const COLORS = [
        { id: 'black', label: t('clothingEditor.colors.black'), hex: '#1C1C1E' },
        { id: 'white', label: t('clothingEditor.colors.white'), hex: '#FFFFFF' },
        { id: 'grey', label: t('clothingEditor.colors.grey'), hex: '#8E8E93' },
        { id: 'beige', label: t('clothingEditor.colors.beige'), hex: '#C7B299' },
        { id: 'cream', label: t('clothingEditor.colors.cream') || 'Cream', hex: '#FFFDD0' },
        { id: 'brown', label: t('clothingEditor.colors.brown'), hex: '#8B4513' },
        { id: 'red', label: t('clothingEditor.colors.red'), hex: '#FF3B30' },
        { id: 'pink', label: t('clothingEditor.colors.pink') || 'Pink', hex: '#FF6B9D' },
        { id: 'orange', label: t('clothingEditor.colors.orange') || 'Orange', hex: '#FF9500' },
        { id: 'yellow', label: t('clothingEditor.colors.yellow') || 'Yellow', hex: '#FFCC00' },
        { id: 'green', label: t('clothingEditor.colors.green'), hex: '#34C759' },
        { id: 'teal', label: t('clothingEditor.colors.teal') || 'Teal', hex: '#5AC8FA' },
        { id: 'blue', label: t('clothingEditor.colors.blue'), hex: '#007AFF' },
        { id: 'navy', label: t('clothingEditor.colors.navy') || 'Navy', hex: '#1B2A4A' },
        { id: 'purple', label: t('clothingEditor.colors.purple') || 'Purple', hex: '#AF52DE' },
        { id: 'multicolor', label: t('clothingEditor.colors.multicolor') || 'Multi', hex: '#FF6B6B' },
    ];

    const SEASONS = [
        { id: 'summer', label: t('clothingEditor.seasons.summer') },
        { id: 'winter', label: t('clothingEditor.seasons.winter') },
        { id: 'autumn', label: t('clothingEditor.seasons.autumn') },
        { id: 'spring', label: t('clothingEditor.seasons.spring') },
    ];

    const WEATHER = [
        { id: 'rain', icon: 'rainy-outline', label: t('clothingEditor.weather.rain') },
        { id: 'sun', icon: 'sunny-outline', label: t('clothingEditor.weather.sunny') },
        { id: 'snow', icon: 'snow-outline', label: t('clothingEditor.weather.snow') },
        { id: 'wind', icon: 'flag-outline', label: t('clothingEditor.weather.wind') },
    ];

    // Existing item editing mode
    const existingItem = route.params?.existingItem as ClothingItem | undefined;
    const isEditingExisting = !!existingItem;
    const [isSaving, setIsSaving] = useState(false);
    const saveInFlight = useRef(false);
    const enhanceInFlight = useRef(false);
    const mountedRef = useRef(true);
    const tempEnhancedFilesRef = useRef<string[]>([]);
    const retainedCreate = useRef<{ owner: string; source: string | undefined; id: string } | null>(null);

    const domainSeasonToEditor = (season?: string): string => {
        if (season === 'fall') return 'autumn';
        return season || 'spring';
    };
    const editorSeasonToDomain = (season: string): Season => {
        if (season === 'autumn') return 'fall';
        return season as Season;
    };

    const [analysisMetadata, setAnalysisMetadata] = useState<ProcessingResult | null>(null);

    // Full-quality original URI — never overwritten by downscaled AI previews
    const itemImageUri = existingItem?.imageUrl || route.params?.imageUri || imageUri;
    const [originalImageUri, setOriginalImageUri] = useState<string | undefined>(itemImageUri);
    const [enhancedImageUri, setEnhancedImageUri] = useState<string | null>(null);
    const [useEnhanced, setUseEnhanced] = useState(false);
    const [isEnhancing, setIsEnhancing] = useState(false);
    const [enhanceError, setEnhanceError] = useState<string | null>(null);
    const [postSaveItem, setPostSaveItem] = useState<{
        id: string;
        imageUrl?: string;
        name?: string;
        type?: string;
        macroCategory?: string;
        color?: string;
    } | null>(null);
    const activeImageUri = useEnhanced && enhancedImageUri ? enhancedImageUri : originalImageUri;

    useEffect(() => {
        setOriginalImageUri(itemImageUri);
    }, [itemImageUri]);

    useEffect(() => {
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
            if (!saveInFlight.current && typeof FileSystem.deleteAsync === 'function') {
                for (const tempUri of tempEnhancedFilesRef.current) {
                    void FileSystem.deleteAsync(tempUri, { idempotent: true }).catch(() => undefined);
                }
            }
        };
    }, []);

    const detectedType = existingItem?.subCategory || route.params?.detectedType || initialData?.type || 'tops';
    const detectedColor = (existingItem?.primaryColor ? mapColorToId(existingItem.primaryColor) : undefined)
        || route.params?.detectedColor || initialData?.color || 'beige';
    const detectedStyle: string | undefined = route.params?.detectedStyle ?? analysisMetadata?.classification?.attributes.style;
    const detectedMaterial: string | undefined = existingItem?.material ?? route.params?.detectedMaterial ?? analysisMetadata?.classification?.attributes.material ?? undefined;
    const aiConfidence: number | undefined = existingItem?.detectionConfidence ?? route.params?.aiConfidence ?? analysisMetadata?.classification?.confidence;
    const detectedDescription: string | undefined = existingItem?.name || route.params?.detectedDescription || analysisMetadata?.description || undefined;
    const detectedPattern = existingItem?.pattern ?? route.params?.detectedItem?.pattern ?? '';
    const detectedSpecificType = route.params?.detectedItem?.specificType || route.params?.detectedItem?.itemType || analysisMetadata?.classification?.category;

    // Non-blocking background AI classification when opened with just imageUri
    const [isAnalyzing, setIsAnalyzing] = useState(!isEditingExisting && !route.params?.detectedType && !!itemImageUri);
    const userTouchedFields = useRef<{ type: boolean; color: boolean; season: boolean; weather: boolean }>({
        type: false,
        color: false,
        season: false,
        weather: false,
    });

    const [selectedType, setSelectedType] = useState(
        isEditingExisting && existingItem
            ? mapCategoryToType(`${existingItem.name || ''} ${existingItem.subCategory || ''}`, existingItem.category || '')
            : detectedType
    );
    const [selectedColor, setSelectedColor] = useState(detectedColor);
    const [selectedSeason, setSelectedSeason] = useState(
        isEditingExisting && existingItem?.seasons?.length
            ? domainSeasonToEditor(existingItem.seasons[0])
            : (route.params?.detectedType
                ? inferSeasonFromType(detectedType, detectedMaterial)
                : 'spring')
    );
    const [selectedWeather, setSelectedWeather] = useState<string[]>(
        isEditingExisting && existingItem
            ? inferWeatherFromType(detectedType, detectedMaterial)
            : (route.params?.detectedType
                ? inferWeatherFromType(detectedType, detectedMaterial)
                : ['sun'])
    );

    // Live AI analysis when editor opened with just imageUri (no pre-classified data).
    // Resizes a separate lightweight <=768px JPEG preview without altering originalImageUri.
    useEffect(() => {
        if (!isAnalyzing || !itemImageUri) return;

        const revision = authEvents.getRevision();
        let cancelled = false;
        const canApply = () => !cancelled && revision === authEvents.getRevision();
        const analyzeEditorImage = async () => {
            try {
                let previewBase64: string;
                let sourceForResize = itemImageUri;
                let cleanupRemoteTemp: (() => Promise<void>) | undefined;
                let manipulatedTempUri: string | undefined;
                try {
                    if (/^https?:\/\//i.test(itemImageUri) && FileSystem.cacheDirectory && typeof FileSystem.downloadAsync === 'function') {
                        const downloaded = await downloadToCacheTemp(itemImageUri, 'classify-src');
                        sourceForResize = downloaded.localUri;
                        cleanupRemoteTemp = downloaded.cleanup;
                        if (!canApply()) return;
                    } else if (/^file:/i.test(itemImageUri) && typeof authEvents !== 'undefined' && typeof resolvePendingWardrobeImage === 'function') {
                        const owner = authEvents.getUserId();
                        sourceForResize = (owner && resolvePendingWardrobeImage(itemImageUri, owner)) || itemImageUri;
                    }
                    const manipulated = await ImageManipulator.manipulateAsync(
                        sourceForResize,
                        [{ resize: { width: CLASSIFICATION_PREVIEW_MAX_EDGE } }],
                        { compress: 0.75, format: ImageManipulator.SaveFormat.JPEG, base64: true }
                    );
                    manipulatedTempUri = manipulated?.uri;
                    if (!canApply()) return;
                    if (manipulated?.base64) {
                        previewBase64 = manipulated.base64;
                    } else if (manipulated?.uri) {
                        previewBase64 = await FileSystem.readAsStringAsync(manipulated.uri, { encoding: 'base64' });
                    } else {
                        previewBase64 = await FileSystem.readAsStringAsync(sourceForResize, { encoding: 'base64' });
                    }
                } catch {
                    if (!canApply()) return;
                    if (/^data:/i.test(itemImageUri)) {
                        previewBase64 = itemImageUri;
                    } else if (/^https?:\/\//i.test(itemImageUri)) {
                        previewBase64 = await readFullQualityImageBase64(itemImageUri);
                    } else {
                        previewBase64 = await FileSystem.readAsStringAsync(itemImageUri, { encoding: 'base64' });
                    }
                } finally {
                    if (manipulatedTempUri && manipulatedTempUri !== sourceForResize && typeof FileSystem.deleteAsync === 'function') {
                        await FileSystem.deleteAsync(manipulatedTempUri, { idempotent: true }).catch(() => undefined);
                    }
                    if (cleanupRemoteTemp) await cleanupRemoteTemp();
                }
                if (!canApply()) return;
                const aiResult = await ExternalAIService.classifyOnly(previewBase64);
                if (!canApply()) return;
                if (!aiResult.success || !aiResult.classification) throw new Error('classification_unavailable');
                const cat = aiResult.classification.category.toLowerCase();
                const sec = aiResult.classification.section.toLowerCase();
                const newType = mapCategoryToType(cat, sec);
                const newColor = mapColorToId(aiResult.classification.attributes?.color || '');
                setAnalysisMetadata(aiResult);
                if (!userTouchedFields.current?.type) setSelectedType(newType);
                if (!userTouchedFields.current?.color) setSelectedColor(newColor);
                if (!userTouchedFields.current?.season) {
                    setSelectedSeason(inferSeasonFromType(newType, aiResult.classification.attributes?.material));
                }
                if (!userTouchedFields.current?.weather) {
                    setSelectedWeather(inferWeatherFromType(newType, aiResult.classification.attributes?.material));
                }
            } catch {
                if (canApply()) Alert.alert(t('videoAnalysis.analysisFailed'), t('videoAnalysis.somethingWrong'));
            } finally {
                if (canApply()) setIsAnalyzing(false);
            }
        };
        void analyzeEditorImage();
        return () => { cancelled = true; };
    }, []);

    const handleTypeSelect = (typeId: string) => {
        userTouchedFields.current.type = true;
        setSelectedType(typeId);
        Haptics.selectionAsync();
    };

    const handleColorSelect = (colorId: string) => {
        userTouchedFields.current.color = true;
        setSelectedColor(colorId);
        Haptics.selectionAsync();
    };

    const handleSeasonSelect = (seasonId: string) => {
        userTouchedFields.current.season = true;
        setSelectedSeason(seasonId);
        Haptics.selectionAsync();
    };

    const toggleWeather = (weatherId: string) => {
        userTouchedFields.current.weather = true;
        setSelectedWeather(prev =>
            prev.includes(weatherId)
                ? prev.filter(w => w !== weatherId)
                : [...prev, weatherId]
        );
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    };

    const handleEnhancePhoto = async () => {
        const sourceUri = originalImageUri;
        if (!sourceUri || isEnhancing || enhanceInFlight.current) return;
        enhanceInFlight.current = true;
        setIsEnhancing(true);
        setEnhanceError(null);
        const revision = authEvents.getRevision();
        const canApply = () => mountedRef.current && revision === authEvents.getRevision();

        try {
            const fullBase64 = await prepareEnhancePhotoPayload(sourceUri);
            if (!canApply()) return;
            const result = await ExternalAIService.enhancePhoto(fullBase64, {
                dewrinkle: true,
                backgroundHex: '#FFFFFF',
            });
            if (!canApply()) return;
            if (!result?.success || !result.enhancedImageDataUrl) {
                throw new Error(result?.error || 'enhance_unavailable');
            }
            const persisted = await persistEnhancedPhotoPreview(result.enhancedImageDataUrl, result.mimeType, 'enhanced');
            if (!canApply()) {
                if (persisted.isTempCacheFile && typeof FileSystem.deleteAsync === 'function') {
                    await FileSystem.deleteAsync(persisted.uri, { idempotent: true }).catch(() => undefined);
                }
                return;
            }
            if (persisted.isTempCacheFile) {
                tempEnhancedFilesRef.current.push(persisted.uri);
            }
            setEnhancedImageUri(persisted.uri);
            setUseEnhanced(true);
            setEnhanceError(null);
            Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
        } catch {
            if (canApply()) {
                setEnhanceError(t('clothingEditor.enhanceFailed'));
            }
        } finally {
            enhanceInFlight.current = false;
            if (canApply()) setIsEnhancing(false);
        }
    };

    const saveChanges = async () => {
        const saveRevision = authEvents.getRevision();
        const data: ClothingData = {
            type: selectedType,
            color: selectedColor,
            season: selectedSeason,
            weather: selectedWeather,
        };

        // If onSave callback provided, use it
        if (onSave) {
            await onSave(data);
            if (saveRevision === authEvents.getRevision()) Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
            return;
        }

        const selectedColorData = COLORS.find(c => c.id === selectedColor) || COLORS[2];
        const hasEnhancedPhoto =
            typeof useEnhanced !== 'undefined' &&
            useEnhanced &&
            typeof enhancedImageUri === 'string' &&
            enhancedImageUri.length > 0;
        const resolvedSaveImageUri = hasEnhancedPhoto
            ? enhancedImageUri
            : (typeof originalImageUri === 'string' ? originalImageUri : itemImageUri);

        // Editing existing item
        if (isEditingExisting && existingItem) {
            const revision = authEvents.getRevision();
            try {
                const updateItemInStore = useWardrobeStore.getState().updateItem;
                const updates: Partial<ClothingItem> = {
                    ...(selectedType !== mapCategoryToType(`${existingItem.name || ''} ${existingItem.subCategory || ''}`, existingItem.category || '') || normalizeCategory(existingItem.category || '') !== normalizeCategory(selectedType) ? {
                        category: selectedType === 'sportswear' || selectedType === 'homewear' ? existingItem.category : normalizeCategory(selectedType),
                        subCategory: selectedType,
                    } : {}),
                    primaryColor: selectedColorData.id,
                    colorHex: selectedColorData.hex,
                    seasons: [editorSeasonToDomain(selectedSeason)] as Season[],
                };
                if (hasPendingItemCreate(existingItem.id)) {
                    await flushPendingItemCreateBeforeSave(existingItem.id);
                    if (revision !== authEvents.getRevision()) return;
                }
                await saveClothingEdits(existingItem.id, updates);
                if (revision !== authEvents.getRevision()) return;
                let finalUpdates: Partial<ClothingItem> = updates;
                if (hasEnhancedPhoto && enhancedImageUri !== existingItem.imageUrl) {
                    const media = await saveClothingMediaUpdate(existingItem.id, enhancedImageUri);
                    if (revision !== authEvents.getRevision()) return;
                    if (!media || media.id !== existingItem.id || !media.imageUrl) {
                        throw new Error('Item media save was not confirmed');
                    }
                    finalUpdates = {
                        ...updates,
                        imageUrl: media.imageUrl,
                        thumbnailUrl: media.thumbnailUrl,
                    };
                }
                updateItemInStore(existingItem.id, finalUpdates);
                Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
                Alert.alert(
                    t('clothingEditor.saved'),
                    t('clothingEditor.itemAddedToWardrobe'),
                    [{ text: t('clothingEditor.ok'), onPress: () => navigation.goBack() }]
                );
            } catch (error: any) {
                console.error('Failed to update item:', error);
                if (revision === authEvents.getRevision()) Alert.alert(t('clothingEditor.error'), t('clothingEditor.failedToSaveItem'));
            }
            return;
        }

        // Otherwise save new item to wardrobe
        const { user } = useAuthStore.getState();
        if (!user) {
            Alert.alert(t('clothingEditor.loginRequired'), t('clothingEditor.pleaseLoginToSave'));
            return;
        }

        const addItem = useWardrobeStore.getState().addItem;

        try {
            const itemInput = {
                userId: user.id,
                imageUrl: resolvedSaveImageUri || '',
                category: selectedType as any,
                subCategory: detectedSpecificType && mapCategoryToType(detectedSpecificType) === selectedType
                    ? detectedSpecificType : selectedType,
                primaryColor: selectedColorData.id,
                colorHex: selectedColorData.hex,
                pattern: typeof detectedPattern === 'string' ? detectedPattern : '',
                material: detectedMaterial || '',
                brand: '',
                name: detectedDescription
                    ? detectedDescription.slice(0, 60)
                    : `${selectedColorData.label} ${selectedType}`,
                seasons: [editorSeasonToDomain(selectedSeason)] as Season[],
                occasions: styleToOccasions(detectedStyle),
                ...(typeof aiConfidence === 'number' && Number.isFinite(aiConfidence) && aiConfidence >= 0 && aiConfidence <= 1
                    ? { detectionConfidence: aiConfidence } : {}),
            };
            if (route.params?.scanReviewItemId) await addItem(itemInput, { idempotencyId: route.params.scanReviewItemId });
            else if (retainedCreate.current?.owner === user.id && retainedCreate.current.source === itemImageUri) {
                await addItem(itemInput, { idempotencyId: retainedCreate.current.id });
            } else await addItem(itemInput);
            if (saveRevision !== authEvents.getRevision()) return;
            if (route.params?.scanReviewId && route.params.scanReviewItemId) {
                await flushWardrobePersistence();
                if (saveRevision !== authEvents.getRevision()) return;
                try { await acknowledgeScanReviewItem(user.id, route.params.scanReviewId, route.params.scanReviewItemId); }
                catch { console.warn('Saved wardrobe item; scan-review acknowledgement will need retry'); }
            }
            Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);

            const storeState = useWardrobeStore.getState();
            const expectedId =
                route.params?.scanReviewItemId ||
                (retainedCreate.current?.owner === user.id && retainedCreate.current.source === itemImageUri
                    ? retainedCreate.current.id
                    : undefined);
            const savedItem =
                (expectedId ? storeState.items?.find((item) => item.id === expectedId) : undefined) ||
                storeState.items?.[0];

            if (typeof setPostSaveItem === 'function') {
                setPostSaveItem({
                    id: savedItem?.id || expectedId || '',
                    imageUrl: savedItem?.imageUrl || resolvedSaveImageUri || undefined,
                    name: savedItem?.name || itemInput.name,
                    type: savedItem?.subCategory || savedItem?.category || itemInput.subCategory || itemInput.category,
                    macroCategory: savedItem?.category || itemInput.category,
                    color: savedItem?.primaryColor || itemInput.primaryColor,
                });
            } else {
                Alert.alert(
                    t('clothingEditor.saved'),
                    t('clothingEditor.itemAddedToWardrobe'),
                    [{ text: t('clothingEditor.ok'), onPress: () => navigation.goBack() }]
                );
            }
        } catch (error: any) {
            if (saveRevision !== authEvents.getRevision()) return;
            if (error?.code === 'WARDROBE_LIMIT_REACHED') {
                if (error.savedLocally && typeof error.itemId === 'string') {
                    retainedCreate.current = { owner: user.id, source: itemImageUri, id: error.itemId };
                }
                Alert.alert(
                    t('clothingEditor.wardrobeFull'),
                    error.savedLocally ? t('wardrobeSync.capacityMessage', { limit: error.limit ?? 20 })
                        : t('clothingEditor.freePlanLimit', { limit: error.limit ?? 20 }),
                    [
                        { text: t('clothingEditor.maybeLater'), style: 'cancel' },
                        {
                            text: t('clothingEditor.upgrade'),
                            style: 'default',
                            onPress: () => (navigation as any).navigate('Paywall', {
                                triggerFeature: 'wardrobeItems',
                                reason: 'quota_reached',
                            }),
                        },
                    ]
                );
                return;
            }
            console.error('Failed to save item:', error);
            Alert.alert(t('clothingEditor.error'), t('clothingEditor.failedToSaveItem'));
        }
    };

    const handleSave = async () => {
        // A ref closes the same-tick window before React renders disabled=true.
        // Background classification never blocks saving.
        if (saveInFlight.current) return;
        saveInFlight.current = true;
        setIsSaving(true);
        const revision = authEvents.getRevision();
        try {
            await saveChanges();
        } catch (error) {
            console.error('Failed to save item:', error);
            if (revision === authEvents.getRevision()) Alert.alert(t('clothingEditor.error'), t('clothingEditor.failedToSaveItem'));
        } finally {
            saveInFlight.current = false;
            if (mountedRef.current) setIsSaving(false);
        }
    };

    const handleDelete = useCallback(() => {
        if (!existingItem) return;
        Alert.alert(
            t('clothingDetail.removeFromWardrobe'),
            'This cannot be undone.',
            [
                { text: 'Cancel', style: 'cancel' },
                {
                    text: 'Remove',
                    style: 'destructive',
                    onPress: async () => {
                        try {
                            const removeItem = useWardrobeStore.getState().removeItem;
                            await removeItem(existingItem.id);
                            navigation.goBack();
                        } catch {
                            Alert.alert('Error', 'Failed to remove item. Please try again.');
                        }
                    },
                },
            ]
        );
    }, [existingItem, navigation]);

    const handleClose = () => {
        if (onCancel) {
            onCancel();
            return;
        }
        // Guarded goBack: if this screen was opened with no history behind
        // it (e.g. a deep link that replaced root state), plain goBack()
        // no-ops and strands the user — fall back to the main tabs.
        if (navigation.canGoBack()) {
            navigation.goBack();
        } else {
            (navigation as any).navigate('Main');
        }
    };


    return (
        <View style={styles.container}>
            <StatusBar barStyle="dark-content" />
            <SafeAreaView style={styles.safeArea}>
                {/* Header — explicit back chevron (left) + close (right).
                    Previously only a right-aligned X that could end up under
                    the status bar/overlay area, leaving gesture-only exit
                    (undiscoverable on Android). Both buttons go back. */}
                <View style={styles.header}>
                    <TouchableOpacity
                        onPress={handleClose}
                        style={styles.backButton}
                        testID="clothingEditorBack"
                        accessibilityLabel={t('common.back')}
                        accessibilityRole="button"
                        hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
                    >
                        <Ionicons name="chevron-back" size={26} color="#1C1C1E" />
                    </TouchableOpacity>
                    <View style={styles.headerSpacer} />
                    <TouchableOpacity
                        onPress={handleClose}
                        style={styles.closeButton}
                        accessibilityLabel={t('common.close')}
                        accessibilityRole="button"
                        hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
                    >
                        <Ionicons name="close" size={24} color="#1C1C1E" />
                    </TouchableOpacity>
                </View>

                <ScrollView
                    style={styles.scrollView}
                    contentContainerStyle={styles.content}
                    showsVerticalScrollIndicator={false}
                >
                    {/* Non-blocking AI status badge — hidden when editing existing item */}
                    {!isEditingExisting && isAnalyzing && (
                        <View style={styles.aiBanner} testID="clothingEditorAnalyzingBadge">
                            <ActivityIndicator size="small" color="#007AFF" style={{ marginRight: 8 }} />
                            <ScaledText style={styles.aiBannerText}>{t('clothingEditor.detectingDetails')}</ScaledText>
                        </View>
                    )}
                    {!isEditingExisting && !isAnalyzing && typeof aiConfidence === 'number' && aiConfidence > 0 && aiConfidence <= 1 && (
                        <View style={styles.aiBanner}>
                            <Ionicons name="sparkles" size={14} color="#007AFF" style={{ marginRight: 6 }} />
                            <ScaledText style={styles.aiBannerText}>
                                {t('clothingEditor.aiDetected')}
                            </ScaledText>
                            <View style={styles.aiBannerBadge}>
                                <ScaledText style={styles.aiBannerBadgeText}>
                                    {Math.round(aiConfidence * 100)}% {t('clothingEditor.confidence')}
                                </ScaledText>
                            </View>
                            {detectedMaterial ? (
                                <ScaledText style={styles.aiBannerMaterial}> · {detectedMaterial}</ScaledText>
                            ) : null}
                        </View>
                    )}
                    {detectedDescription && !isEditingExisting ? (
                        <ScaledText style={styles.aiDescription}>{detectedDescription}</ScaledText>
                    ) : null}

                    {/* Clothing Image */}
                    <View style={[styles.imageContainer, useEnhanced && enhancedImageUri ? styles.imageContainerEnhanced : null]}>
                        {activeImageUri ? (
                            <Image source={{ uri: activeImageUri }} style={styles.clothingImage} resizeMode="contain" />
                        ) : (
                            <View style={styles.placeholderImage}>
                                <Ionicons name="shirt-outline" size={64} color="#C7C7CC" />
                            </View>
                        )}
                    </View>

                    {/* Photo Enhancement Controls */}
                    {!!originalImageUri && (
                        <View style={styles.enhanceCard}>
                            {enhancedImageUri ? (
                                <View style={styles.segmentedControl} testID="clothingEditorMediaToggle">
                                    <TouchableOpacity
                                        testID="clothingEditorUseOriginal"
                                        style={[styles.segmentButton, !useEnhanced && styles.segmentButtonActive]}
                                        onPress={() => {
                                            setUseEnhanced(false);
                                            Haptics.selectionAsync();
                                        }}
                                        accessibilityRole="button"
                                        accessibilityState={{ selected: !useEnhanced }}
                                    >
                                        <ScaledText style={[styles.segmentButtonText, !useEnhanced && styles.segmentButtonTextActive]}>
                                            {t('clothingEditor.useOriginal')}
                                        </ScaledText>
                                    </TouchableOpacity>
                                    <TouchableOpacity
                                        testID="clothingEditorUseEnhanced"
                                        style={[styles.segmentButton, useEnhanced && styles.segmentButtonActive]}
                                        onPress={() => {
                                            setUseEnhanced(true);
                                            Haptics.selectionAsync();
                                        }}
                                        accessibilityRole="button"
                                        accessibilityState={{ selected: useEnhanced }}
                                    >
                                        <ScaledText style={[styles.segmentButtonText, useEnhanced && styles.segmentButtonTextActive]}>
                                            {t('clothingEditor.useEnhanced')}
                                        </ScaledText>
                                    </TouchableOpacity>
                                </View>
                            ) : null}

                            <TouchableOpacity
                                testID="clothingEditorEnhanceButton"
                                style={[styles.enhanceButton, (isEnhancing || isSaving) && styles.enhanceButtonBusy]}
                                onPress={handleEnhancePhoto}
                                disabled={isEnhancing || isSaving}
                                accessibilityRole="button"
                                accessibilityState={{ disabled: isEnhancing || isSaving, busy: isEnhancing }}
                                activeOpacity={0.8}
                            >
                                {isEnhancing ? (
                                    <ActivityIndicator size="small" color="#FFFFFF" style={{ marginRight: 8 }} />
                                ) : (
                                    <Ionicons name="sparkles" size={18} color="#FFFFFF" style={{ marginRight: 8 }} />
                                )}
                                <ScaledText style={styles.enhanceButtonText}>
                                    {isEnhancing ? t('clothingEditor.enhancingPhoto') : t('clothingEditor.enhancePhoto')}
                                </ScaledText>
                            </TouchableOpacity>

                            <ScaledText style={styles.enhanceDescription}>
                                {t('clothingEditor.enhanceDescription')}
                            </ScaledText>

                            {enhanceError ? (
                                <ScaledText style={styles.enhanceErrorText} testID="clothingEditorEnhanceError">
                                    {enhanceError}
                                </ScaledText>
                            ) : null}
                        </View>
                    )}

                    {/* Type Section */}
                    <View style={styles.section}>
                        <ScaledText style={styles.sectionLabel}>{t('clothingEditor.type')}</ScaledText>
                        <View style={styles.typeGrid}>
                            {TYPES.map(type => (
                                <TouchableOpacity
                                    key={type.id}
                                    style={[
                                        styles.typeChip,
                                        selectedType === type.id && styles.typeChipSelected,
                                    ]}
                                    onPress={() => handleTypeSelect(type.id)}
                                    activeOpacity={0.7}
                                >
                                    <ScaledText
                                        style={[
                                            styles.typeChipText,
                                            selectedType === type.id && styles.typeChipTextSelected,
                                        ]}
                                    >
                                        {type.label}
                                    </ScaledText>
                                </TouchableOpacity>
                            ))}
                        </View>
                    </View>

                    {/* Colour Section */}
                    <View style={styles.section}>
                        <View style={styles.sectionHeader}>
                            <ScaledText style={styles.sectionLabel}>{t('clothingEditor.colour')}</ScaledText>
                            <ScaledText style={styles.allLink}>{COLORS.find(c => c.id === selectedColor)?.label || ''}</ScaledText>
                        </View>
                        <ScrollView
                            horizontal
                            showsHorizontalScrollIndicator={false}
                            contentContainerStyle={styles.colorRow}
                            style={styles.colorScrollView}
                        >
                            {COLORS.map(color => (
                                <TouchableOpacity
                                    key={color.id}
                                    style={[
                                        styles.colorCircle,
                                        { backgroundColor: color.hex },
                                        (color.id === 'white' || color.id === 'cream' || color.id === 'beige') && styles.colorCircleLight,
                                        selectedColor === color.id && styles.colorCircleSelected,
                                    ]}
                                    onPress={() => handleColorSelect(color.id)}
                                    activeOpacity={0.7}
                                    accessibilityLabel={color.label}
                                    accessibilityRole="button"
                                    accessibilityState={{ selected: selectedColor === color.id }}
                                >
                                    {selectedColor === color.id && (
                                        <Ionicons
                                            name="checkmark"
                                            size={16}
                                            color={(color.id === 'white' || color.id === 'cream' || color.id === 'beige' || color.id === 'yellow') ? '#1C1C1E' : '#FFFFFF'}
                                        />
                                    )}
                                </TouchableOpacity>
                            ))}
                        </ScrollView>
                    </View>

                    {/* Season Section */}
                    <View style={styles.section}>
                        <ScaledText style={styles.sectionLabel}>{t('clothingEditor.seasonLabel')}</ScaledText>
                        <View style={styles.seasonRow}>
                            {SEASONS.map(season => (
                                <TouchableOpacity
                                    key={season.id}
                                    style={[
                                        styles.seasonChip,
                                        selectedSeason === season.id && styles.seasonChipSelected,
                                    ]}
                                    onPress={() => handleSeasonSelect(season.id)}
                                    activeOpacity={0.7}
                                >
                                    <ScaledText
                                        style={[
                                            styles.seasonChipText,
                                            selectedSeason === season.id && styles.seasonChipTextSelected,
                                        ]}
                                    >
                                        {season.label}
                                    </ScaledText>
                                </TouchableOpacity>
                            ))}
                        </View>
                    </View>

                    {/* Weather Section */}
                    <View style={styles.section}>
                        <ScaledText style={styles.sectionLabel}>{t('clothingEditor.weatherLabel')}</ScaledText>
                        <View style={styles.weatherRow}>
                            {WEATHER.map(weather => {
                                const isSelected = selectedWeather.includes(weather.id);
                                return (
                                    <TouchableOpacity
                                        key={weather.id}
                                        style={[
                                            styles.weatherCircle,
                                            isSelected && styles.weatherCircleSelected,
                                        ]}
                                        onPress={() => toggleWeather(weather.id)}
                                        activeOpacity={0.7}
                                    >
                                        <Ionicons
                                            name={weather.icon as any}
                                            size={22}
                                            color={isSelected ? '#FFFFFF' : '#8E8E93'}
                                        />
                                    </TouchableOpacity>
                                );
                            })}
                        </View>
                    </View>

                    {/* Delete button when editing existing */}
                    {isEditingExisting && (
                        <TouchableOpacity
                            style={styles.deleteButton}
                            onPress={handleDelete}
                            activeOpacity={0.7}
                        >
                            <Ionicons name="trash-outline" size={18} color="#FF3B30" style={{ marginRight: 6 }} />
                            <ScaledText style={styles.deleteButtonText}>{t('clothingDetail.removeFromWardrobe')}</ScaledText>
                        </TouchableOpacity>
                    )}

                    {/* Bottom padding for save button */}
                    <View style={{ height: 100 }} />
                </ScrollView>

                {/* Save Button — never blocked by background AI classification */}
                <View style={styles.saveButtonContainer}>
                    <TouchableOpacity
                        testID="clothingEditorSave"
                        accessibilityRole="button"
                        style={styles.saveButton}
                        onPress={handleSave}
                        disabled={isSaving}
                        accessibilityState={{ disabled: isSaving, busy: isSaving }}
                        activeOpacity={0.8}
                    >
                        <ScaledText style={styles.saveButtonText}>
                            {isSaving ? t('clothingEditor.saving') : isEditingExisting ? t('clothingEditor.updateItem') : t('clothingEditor.save')}
                        </ScaledText>
                    </TouchableOpacity>
                </View>
            </SafeAreaView>

            {/* Post-save next-step sheet */}
            <Modal
                visible={postSaveItem !== null}
                transparent
                animationType="fade"
                onRequestClose={() => {
                    setPostSaveItem(null);
                    navigation.goBack();
                }}
            >
                <View style={styles.postSaveOverlay}>
                    <Pressable
                        style={StyleSheet.absoluteFill}
                        onPress={() => {
                            setPostSaveItem(null);
                            navigation.goBack();
                        }}
                    />
                    <View style={styles.postSaveCard}>
                        <View style={styles.postSaveHandle} />
                        <View style={styles.postSaveHeader}>
                            {postSaveItem?.imageUrl ? (
                                <View style={styles.postSaveThumbWrap}>
                                    <Image
                                        source={{ uri: postSaveItem.imageUrl }}
                                        style={styles.postSaveThumb}
                                        resizeMode="cover"
                                    />
                                    <View style={styles.postSaveCheckBadge}>
                                        <Ionicons name="checkmark" size={13} color="#FFFFFF" />
                                    </View>
                                </View>
                            ) : (
                                <View style={styles.postSaveSuccessIcon}>
                                    <Ionicons name="checkmark-circle" size={32} color="#22C55E" />
                                </View>
                            )}
                            <View style={styles.postSaveHeaderText}>
                                <ScaledText style={styles.postSaveTitle}>
                                    {t('clothingEditor.postSaveTitle', { defaultValue: 'Added to your closet!' })}
                                </ScaledText>
                                <ScaledText style={styles.postSaveSubtitle}>
                                    {t('clothingEditor.postSaveSubtitle', {
                                        defaultValue: 'Ready to see how this piece styles with your wardrobe?',
                                    })}
                                </ScaledText>
                            </View>
                        </View>

                        <View style={styles.postSaveActions}>
                            <TouchableOpacity
                                testID="clothingEditorStyleNow"
                                style={styles.postSavePrimaryBtn}
                                activeOpacity={0.86}
                                accessibilityRole="button"
                                onPress={() => {
                                    const saved = postSaveItem;
                                    setPostSaveItem(null);
                                    (navigation as any).navigate('AIOutfit', saved?.id ? {
                                        source: 'wardrobe',
                                        baseItemId: saved.id,
                                        baseItem: {
                                            id: saved.id,
                                            imageUrl: saved.imageUrl,
                                            name: saved.name,
                                            type: saved.type,
                                            macroCategory: saved.macroCategory,
                                            color: saved.color,
                                        },
                                    } : { source: 'wardrobe' });
                                }}
                            >
                                <Ionicons name="sparkles" size={18} color="#FFFFFF" />
                                <ScaledText style={styles.postSavePrimaryText}>
                                    {t('clothingEditor.styleThisPiece', { defaultValue: 'Style this piece now' })}
                                </ScaledText>
                            </TouchableOpacity>

                            <TouchableOpacity
                                testID="clothingEditorAddAnother"
                                style={styles.postSaveSecondaryBtn}
                                activeOpacity={0.82}
                                accessibilityRole="button"
                                onPress={() => {
                                    setPostSaveItem(null);
                                    if (typeof (navigation as any).replace === 'function') {
                                        (navigation as any).replace('Camera', { initialMode: 'photo' });
                                    } else {
                                        (navigation as any).navigate('Camera', { initialMode: 'photo' });
                                    }
                                }}
                            >
                                <Ionicons name="add-circle-outline" size={18} color="#1C1C1E" />
                                <ScaledText style={styles.postSaveSecondaryText}>
                                    {t('clothingEditor.addAnotherItem', { defaultValue: 'Add another item' })}
                                </ScaledText>
                            </TouchableOpacity>

                            <TouchableOpacity
                                testID="clothingEditorBackToCloset"
                                style={styles.postSaveTertiaryBtn}
                                activeOpacity={0.75}
                                accessibilityRole="button"
                                onPress={() => {
                                    setPostSaveItem(null);
                                    navigation.goBack();
                                }}
                            >
                                <ScaledText style={styles.postSaveTertiaryText}>
                                    {t('clothingEditor.backToCloset', { defaultValue: 'Back to Closet' })}
                                </ScaledText>
                            </TouchableOpacity>
                        </View>
                    </View>
                </View>
            </Modal>
        </View>
    );
};

const styles = StyleSheet.create({
    container: {
        flex: 1,
        backgroundColor: '#FFFFFF',
        position: 'absolute',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
    },
    safeArea: {
        flex: 1,
    },
    header: {
        flexDirection: 'row',
        alignItems: 'center',
        paddingHorizontal: 16,
        paddingTop: 8,
        paddingBottom: 8,
    },
    backButton: {
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: '#F2F2F7',
        alignItems: 'center',
        justifyContent: 'center',
    },
    headerSpacer: {
        flex: 1,
    },
    closeButton: {
        width: 40,
        height: 40,
        borderRadius: 20,
        backgroundColor: '#F2F2F7',
        alignItems: 'center',
        justifyContent: 'center',
    },
    scrollView: {
        flex: 1,
    },
    content: {
        paddingHorizontal: 24,
    },
    imageContainer: {
        alignItems: 'center',
        marginBottom: 14,
        height: 280,
        borderRadius: 16,
        overflow: 'hidden',
        backgroundColor: '#F2F2F7',
    },
    imageContainerEnhanced: {
        backgroundColor: '#FFFFFF',
        borderWidth: 1,
        borderColor: '#E5E5EA',
    },
    clothingImage: {
        width: '100%',
        height: '100%',
        borderRadius: 16,
    },
    enhanceCard: {
        marginBottom: 24,
        gap: 10,
    },
    segmentedControl: {
        flexDirection: 'row',
        backgroundColor: '#F2F2F7',
        borderRadius: 12,
        padding: 3,
    },
    segmentButton: {
        flex: 1,
        paddingVertical: 8,
        borderRadius: 10,
        alignItems: 'center',
        justifyContent: 'center',
    },
    segmentButtonActive: {
        backgroundColor: '#FFFFFF',
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 1 },
        shadowOpacity: 0.08,
        shadowRadius: 2,
    },
    segmentButtonText: {
        fontSize: 13,
        fontWeight: '500',
        color: '#636366',
    },
    segmentButtonTextActive: {
        color: '#1C1C1E',
        fontWeight: '600',
    },
    enhanceButton: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        backgroundColor: '#1C1C1E',
        paddingVertical: 12,
        paddingHorizontal: 16,
        borderRadius: 14,
    },
    enhanceButtonBusy: {
        opacity: 0.75,
    },
    enhanceButtonText: {
        color: '#FFFFFF',
        fontSize: 15,
        fontWeight: '600',
    },
    enhanceDescription: {
        fontSize: 12,
        color: '#636366',
        textAlign: 'center',
        lineHeight: 16,
    },
    enhanceErrorText: {
        fontSize: 13,
        color: '#FF3B30',
        textAlign: 'center',
    },
    placeholderImage: {
        width: '100%',
        height: '100%',
        borderRadius: 16,
        backgroundColor: '#F2F2F7',
        alignItems: 'center',
        justifyContent: 'center',
    },
    section: {
        marginBottom: 24,
    },
    sectionHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: 12,
    },
    sectionLabel: {
        fontSize: 16,
        fontWeight: '600',
        color: '#1C1C1E',
        marginBottom: 12,
    },
    allLink: {
        fontSize: 14,
        color: '#8E8E93',
    },
    // Type
    typeGrid: {
        flexDirection: 'row',
        flexWrap: 'wrap',
        gap: 8,
    },
    typeChip: {
        paddingHorizontal: 16,
        paddingVertical: 8,
        borderRadius: 20,
        backgroundColor: '#F2F2F7',
        borderWidth: 1,
        borderColor: '#E5E5EA',
    },
    typeChipSelected: {
        backgroundColor: '#E5E5EA',
        borderColor: '#C7C7CC',
    },
    typeChipText: {
        fontSize: 14,
        color: '#1C1C1E',
        fontWeight: '500',
    },
    typeChipTextSelected: {
        fontWeight: '600',
    },
    // Color
    colorScrollView: {
        marginHorizontal: -4,
    },
    colorRow: {
        flexDirection: 'row',
        gap: 10,
        paddingVertical: 4,
        paddingHorizontal: 4,
    },
    colorCircle: {
        width: 44,
        height: 44,
        borderRadius: 22,
        alignItems: 'center',
        justifyContent: 'center',
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 1 },
        shadowOpacity: 0.15,
        shadowRadius: 2,
    },
    colorCircleLight: {
        borderWidth: 1.5,
        borderColor: '#D1D1D6',
    },
    colorCircleSelected: {
        borderWidth: 3,
        borderColor: '#007AFF',
        shadowColor: '#007AFF',
        shadowOpacity: 0.4,
        shadowRadius: 6,
        shadowOffset: { width: 0, height: 0 },
    },
    // Season
    seasonRow: {
        flexDirection: 'row',
        gap: 8,
    },
    seasonChip: {
        paddingHorizontal: 16,
        paddingVertical: 8,
        borderRadius: 20,
        backgroundColor: '#F2F2F7',
        borderWidth: 1,
        borderColor: '#E5E5EA',
    },
    seasonChipSelected: {
        backgroundColor: '#E5E5EA',
        borderColor: '#C7C7CC',
    },
    seasonChipText: {
        fontSize: 14,
        color: '#1C1C1E',
        fontWeight: '500',
    },
    seasonChipTextSelected: {
        fontWeight: '600',
    },
    // Weather
    weatherRow: {
        flexDirection: 'row',
        gap: 12,
    },
    weatherCircle: {
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: '#F2F2F7',
        alignItems: 'center',
        justifyContent: 'center',
        borderWidth: 1,
        borderColor: '#E5E5EA',
    },
    weatherCircleSelected: {
        backgroundColor: '#1C1C1E',
        borderColor: '#1C1C1E',
    },
    // AI Banner
    aiBanner: {
        flexDirection: 'row',
        alignItems: 'center',
        backgroundColor: '#EEF4FF',
        borderRadius: 12,
        paddingHorizontal: 12,
        paddingVertical: 8,
        marginBottom: 12,
        flexWrap: 'wrap',
    },
    aiBannerText: {
        fontSize: 13,
        fontWeight: '600',
        color: '#007AFF',
    },
    aiBannerBadge: {
        backgroundColor: '#007AFF',
        borderRadius: 8,
        paddingHorizontal: 8,
        paddingVertical: 2,
        marginLeft: 8,
    },
    aiBannerBadgeText: {
        fontSize: 11,
        fontWeight: '700',
        color: '#FFFFFF',
    },
    aiBannerMaterial: {
        fontSize: 13,
        color: '#3C3C43',
        marginLeft: 2,
    },
    aiDescription: {
        fontSize: 13,
        color: '#636366',
        marginBottom: 16,
        lineHeight: 18,
        fontStyle: 'italic',
    },
    // Save Button
    saveButtonContainer: {
        position: 'absolute',
        bottom: 0,
        left: 0,
        right: 0,
        paddingHorizontal: 24,
        paddingBottom: 34,
        paddingTop: 16,
        backgroundColor: '#FFFFFF',
        borderTopWidth: 1,
        borderTopColor: '#F2F2F7',
    },
    saveButton: {
        backgroundColor: '#1C1C1E',
        paddingVertical: 16,
        borderRadius: 28,
        alignItems: 'center',
    },
    saveButtonText: {
        color: '#FFFFFF',
        fontSize: 17,
        fontWeight: '600',
    },
    // Delete
    deleteButton: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        paddingVertical: 14,
        borderRadius: 14,
        borderWidth: 1,
        borderColor: '#FFCDD2',
        backgroundColor: '#FFF5F5',
        marginBottom: 8,
    },
    deleteButtonText: {
        fontSize: 15,
        fontWeight: '600',
        color: '#FF3B30',
    },
    // Post-save next-step modal
    postSaveOverlay: {
        flex: 1,
        justifyContent: 'flex-end',
        backgroundColor: 'rgba(5, 7, 15, 0.56)',
    },
    postSaveCard: {
        backgroundColor: '#FFFFFF',
        borderTopLeftRadius: 28,
        borderTopRightRadius: 28,
        paddingHorizontal: 22,
        paddingTop: 10,
        paddingBottom: 34,
        shadowColor: '#000',
        shadowOffset: { width: 0, height: -8 },
        shadowOpacity: 0.16,
        shadowRadius: 24,
        elevation: 18,
    },
    postSaveHandle: {
        alignSelf: 'center',
        width: 40,
        height: 4,
        borderRadius: 2,
        backgroundColor: '#D1D1D6',
        marginBottom: 16,
    },
    postSaveHeader: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 14,
        marginBottom: 20,
    },
    postSaveThumbWrap: {
        width: 60,
        height: 60,
        borderRadius: 16,
        backgroundColor: '#F2F2F7',
        position: 'relative',
    },
    postSaveThumb: {
        width: 60,
        height: 60,
        borderRadius: 16,
    },
    postSaveCheckBadge: {
        position: 'absolute',
        right: -4,
        bottom: -4,
        width: 22,
        height: 22,
        borderRadius: 11,
        backgroundColor: '#22C55E',
        alignItems: 'center',
        justifyContent: 'center',
        borderWidth: 2,
        borderColor: '#FFFFFF',
    },
    postSaveSuccessIcon: {
        width: 52,
        height: 52,
        borderRadius: 26,
        backgroundColor: 'rgba(34,197,94,0.12)',
        alignItems: 'center',
        justifyContent: 'center',
    },
    postSaveHeaderText: {
        flex: 1,
        gap: 3,
    },
    postSaveTitle: {
        fontSize: 19,
        fontWeight: '800',
        color: '#1C1C1E',
        letterSpacing: -0.3,
    },
    postSaveSubtitle: {
        fontSize: 13.5,
        lineHeight: 19,
        color: '#636366',
    },
    postSaveActions: {
        gap: 10,
    },
    postSavePrimaryBtn: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
        backgroundColor: '#1C1C1E',
        minHeight: 52,
        borderRadius: 26,
        paddingHorizontal: 18,
    },
    postSavePrimaryText: {
        color: '#FFFFFF',
        fontSize: 16,
        fontWeight: '700',
    },
    postSaveSecondaryBtn: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
        backgroundColor: '#F2F2F7',
        minHeight: 48,
        borderRadius: 24,
        paddingHorizontal: 18,
    },
    postSaveSecondaryText: {
        color: '#1C1C1E',
        fontSize: 15,
        fontWeight: '600',
    },
    postSaveTertiaryBtn: {
        alignItems: 'center',
        justifyContent: 'center',
        minHeight: 42,
    },
    postSaveTertiaryText: {
        color: '#636366',
        fontSize: 14,
        fontWeight: '600',
    },
});

export default ClothingDetailEditor;
