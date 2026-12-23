/**
 * WardrobeVideoScreen — iOS 26 Tahoe "Liquid Glass" redesign
 *
 * All analysis logic lives in:
 *   src/features/wardrobe/useVideoAnalysis.ts  (hook)
 *   src/features/wardrobe/wardrobeUtils.ts     (pure utils)
 *   src/features/wardrobe/types.ts             (shared types)
 */

import React, { useState, useEffect, useRef, useMemo } from 'react';
import { View, TouchableOpacity, StyleSheet, ScrollView, Alert, Platform, Dimensions, ActivityIndicator, Modal, Pressable } from 'react-native';
import { ScaledText } from '../components/ui/ScaledText';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import * as Haptics from 'expo-haptics';
import * as ImagePicker from 'expo-image-picker';
import { useRoute, RouteProp } from '@react-navigation/native';
import { useAppNavigation } from '../hooks/useAppNavigation';
import { LinearGradient } from 'expo-linear-gradient';
import { BlurView } from 'expo-blur';
import Animated, {
    useSharedValue,
    useAnimatedStyle,
    withRepeat,
    withSequence,
    withTiming,
    FadeIn,
    FadeInDown,
    FadeInUp,
    Easing,
    cancelAnimation,
} from 'react-native-reanimated';
import { authEvents } from '../store/authEvents';
import {
    acknowledgeSavedScanReviewItems,
    listScanReviews,
    loadScanReview,
    subscribeScanReviews,
    type ScanReviewSummary,
} from '../src/services/scanReviews';
import { PendingScanQueue } from '../components/wardrobe/PendingScanQueue';
import CorrectionModal from '../src/components/CorrectionModal';
import { Image } from '../src/components/MediaImage';
import { mapCategoryToType } from '../src/utils/mappingUtils';
import { RootStackParamList } from '../navigation/types';
import { supabase } from '../lib/supabase';
import useAuthStore from '../store/auth';
import useWardrobeStore, { flushWardrobePersistence } from '../store/wardrobeStore';
import uploadQueueProcessor from '../src/services/uploadQueueProcessor';
import { useVideoAnalysis, type DetectedItem } from '../src/features/wardrobe/useVideoAnalysis';
import {
    findLikelyClosetDuplicate,
    mapToClosetCategory,
    resolveColorHex,
    resolveWardrobeItemCategory,
    type ClosetFilterCategory,
} from '../src/features/wardrobe/wardrobeUtils';
import { createLogger } from '../src/utils/logger';
import { useTranslation } from 'react-i18next';

const logger = createLogger('WardrobeVideo');

const { width: SCREEN_WIDTH } = Dimensions.get('window');

const AnimatedBlurView = Animated.createAnimatedComponent(BlurView);

// ─── iOS 26 Tahoe Color Palette ───
const GLASS = {
    bg: 'rgba(255, 255, 255, 0.55)',
    bgLight: 'rgba(255, 255, 255, 0.35)',
    bgDark: 'rgba(0, 0, 0, 0.06)',
    border: 'rgba(255, 255, 255, 0.7)',
    borderSubtle: 'rgba(0, 0, 0, 0.06)',
    innerShadow: 'rgba(255, 255, 255, 0.9)',
    accent: '#007AFF',       // iOS system blue
    accentLight: 'rgba(0, 122, 255, 0.12)',
    accentGlow: 'rgba(0, 122, 255, 0.25)',
    textPrimary: '#1C1C1E',
    textSecondary: 'rgba(60, 60, 67, 0.6)',
    success: '#30D158',      // iOS system green
    successGlow: 'rgba(48, 209, 88, 0.2)',
    warning: '#FF9F0A',      // iOS system orange
    warningGlow: 'rgba(255, 159, 10, 0.16)',
    cardBg: 'rgba(255, 255, 255, 0.65)',
    overlayGradient: ['#F2F1F6', '#E8E7ED', '#DDDCE2'] as const,
};

// ─── Animated Liquid Glass Spinner ───
const LiquidGlassSpinner = () => {
    const rotation = useSharedValue(0);
    const pulse = useSharedValue(1);
    const innerPulse = useSharedValue(0.6);

    useEffect(() => {
        rotation.value = withRepeat(
            withTiming(360, { duration: 2400, easing: Easing.linear }),
            -1, false
        );
        pulse.value = withRepeat(
            withSequence(
                withTiming(1.08, { duration: 1200, easing: Easing.inOut(Easing.sin) }),
                withTiming(1, { duration: 1200, easing: Easing.inOut(Easing.sin) })
            ),
            -1, true
        );
        innerPulse.value = withRepeat(
            withSequence(
                withTiming(1, { duration: 1800, easing: Easing.inOut(Easing.sin) }),
                withTiming(0.6, { duration: 1800, easing: Easing.inOut(Easing.sin) })
            ),
            -1, true
        );
        return () => {
            cancelAnimation(rotation);
            cancelAnimation(pulse);
            cancelAnimation(innerPulse);
        };
    }, []);

    const outerStyle = useAnimatedStyle(() => ({
        transform: [{ scale: pulse.value }],
    }));

    const ringStyle = useAnimatedStyle(() => ({
        transform: [{ rotate: `${rotation.value}deg` }],
    }));

    const glowStyle = useAnimatedStyle(() => ({
        opacity: innerPulse.value,
    }));

    return (
        <Animated.View style={[styles.spinnerContainer, outerStyle]}>
            {/* Outer glow ring */}
            <Animated.View style={[styles.spinnerGlow, glowStyle]} />
            {/* Rotating ring */}
            <Animated.View style={[styles.spinnerRing, ringStyle]}>
                <LinearGradient
                    colors={['rgba(0,122,255,0.6)', 'rgba(0,122,255,0)', 'rgba(0,122,255,0.3)']}
                    start={{ x: 0, y: 0 }}
                    end={{ x: 1, y: 1 }}
                    style={styles.spinnerRingGradient}
                />
            </Animated.View>
            {/* Inner glass orb */}
            <BlurView intensity={40} tint="light" style={styles.spinnerInner}>
                <Ionicons name="sparkles" size={28} color={GLASS.accent} />
            </BlurView>
        </Animated.View>
    );
};

// ─── Glass Step Indicator ───
const GlassStep = ({ icon, label, index }: { icon: string; label: string; index: number }) => (
    <Animated.View entering={FadeInDown.delay(200 + index * 120).springify().damping(18)} style={styles.stepItem}>
        <BlurView intensity={30} tint="light" style={styles.stepGlass}>
            <View style={styles.stepIconGlow}>
                <Ionicons name={icon as any} size={22} color={GLASS.accent} />
            </View>
        </BlurView>
        <ScaledText style={styles.stepLabel}>{label}</ScaledText>
    </Animated.View>
);

// ─── Main Screen Component ───
const WardrobeVideoScreen = () => {
    const { t } = useTranslation();
    const navigation = useAppNavigation();
    const route = useRoute<RouteProp<RootStackParamList, 'WardrobeVideo'>>();

    const { analyzing, progress, results, error, analyzeVideo, analyzeImage, reset, restoreReview } = useVideoAnalysis();
    const lastAttemptRef = useRef<{ type: 'video' | 'image'; uri: string; durationMs?: number } | null>(null);

    const reviewOwner = useAuthStore(state => state.user?.id);
    const [savedReviews, setSavedReviews] = useState<ScanReviewSummary[]>([]);
    const [unavailableReviews, setUnavailableReviews] = useState(0);
    const reviewListOwner = useRef<string | undefined>(undefined);
    const reviewRestorePending = useRef(true);
    const queueGate = useRef({ analyzing, results });
    queueGate.current = { analyzing, results };
    const initialMediaPending = useRef(Boolean(route.params?.imageUri || route.params?.videoUri));
    useEffect(() => {
        uploadQueueProcessor.setAnalysisHook({
            analyzeImage, analyzeVideo, restoreReview,
            canProcess: () => navigation.isFocused() && !reviewRestorePending.current && !initialMediaPending.current && !queueGate.current.analyzing && !queueGate.current.results,
        });
        uploadQueueProcessor.initialize();
        return () => uploadQueueProcessor.destroy();
    }, []);

    useEffect(() => {
        let active = true, version = 0;
        reviewRestorePending.current = true;
        const refresh = async () => {
            const request = ++version;
            if (!reviewOwner || Platform.OS === 'web') { reviewRestorePending.current = false; return; }
            try {
                let unavailable = 0;
                const reviews = await listScanReviews(reviewOwner, count => { unavailable = count; });
                if (!active || request !== version || reviewOwner !== authEvents.getUserId()) return;
                reviewListOwner.current = reviewOwner; setSavedReviews(reviews); setUnavailableReviews(unavailable);
                const currentId = queueGate.current.results?.reviewId;
                const selected = currentId ? reviews.find(review => review.id === currentId)
                    : !initialMediaPending.current && !queueGate.current.analyzing ? reviews[0] : undefined;
                if (selected) {
                    const result = await loadScanReview(reviewOwner, selected.id);
                    if (!active || request !== version || reviewOwner !== authEvents.getUserId()) return;
                    queueGate.current.results = result; restoreReview(result);
                } else if (currentId) { queueGate.current.results = null; reset(); }
            } catch { if (active && reviewOwner === authEvents.getUserId()) Alert.alert(t('common.error'), t('wardrobeVideo.reviewRestoreFailed')); }
            finally { if (active && request === version) { reviewRestorePending.current = false; void uploadQueueProcessor.processQueue(); } }
        };
        void refresh(); const stop = subscribeScanReviews(() => { void refresh(); });
        return () => { active = false; stop(); };
    }, [reviewOwner]);

    const [correctionModal, setCorrectionModal] = useState<{
        visible: boolean;
        item: DetectedItem | null;
        index: number;
    }>({ visible: false, item: null, index: -1 });
    const closetItems = useWardrobeStore(state => state.items);
    const [activeCategoryFilter, setActiveCategoryFilter] = useState<'all' | ClosetFilterCategory>('all');
    const [selectedIndices, setSelectedIndices] = useState<Set<number>>(() => new Set());
    const [preferCutout, setPreferCutout] = useState(true);
    const [editedItems, setEditedItems] = useState<Record<number, Partial<DetectedItem>>>({});
    const [isSavingBatch, setIsSavingBatch] = useState(false);
    const [savingProgress, setSavingProgress] = useState<{ done: number; total: number } | null>(null);
    const [postSaveSummary, setPostSaveSummary] = useState<{
        count: number;
        anchorItem: {
            id: string;
            imageUrl?: string;
            name?: string;
            type?: string;
            macroCategory?: string;
            color?: string;
        } | null;
    } | null>(null);
    const handledRouteMediaRef = useRef<string | null>(null);

    useEffect(() => {
        setActiveCategoryFilter('all');
        setEditedItems({});
        if (!results?.detectedItems?.length) {
            setSelectedIndices(new Set());
            return;
        }
        const existingClosetItems = useWardrobeStore.getState().items;
        const initialSelection = new Set<number>();
        results.detectedItems.forEach((item, index) => {
            if (!findLikelyClosetDuplicate(item, existingClosetItems)) {
                initialSelection.add(index);
            }
        });
        setSelectedIndices(initialSelection);
    }, [results]);

    // Auto-start if params provided (once per unique URI so returning from editor never wipes results)
    React.useEffect(() => {
        const videoUri = route.params?.videoUri;
        const imageUri = route.params?.imageUri;
        const mediaKey = videoUri ? `video:${videoUri}` : imageUri ? `image:${imageUri}` : null;
        if (!mediaKey || handledRouteMediaRef.current === mediaKey) return;
        handledRouteMediaRef.current = mediaKey;

        if (videoUri) {
            initialMediaPending.current = true;
            const durationMs =
                typeof route.params?.durationMs === 'number' && route.params.durationMs > 0
                    ? route.params.durationMs
                    : undefined;
            lastAttemptRef.current = { type: 'video', uri: videoUri, ...(durationMs ? { durationMs } : {}) };
            void analyzeVideo(videoUri, durationMs ? { durationMs } : undefined).finally(() => {
                initialMediaPending.current = false;
            });
        } else if (imageUri) {
            initialMediaPending.current = true;
            lastAttemptRef.current = { type: 'image', uri: imageUri };
            void analyzeImage(imageUri).finally(() => {
                initialMediaPending.current = false;
            });
        }
    }, [route.params?.videoUri, route.params?.imageUri, route.params?.durationMs]);

    const requestPermissions = async (): Promise<boolean> => {
        if (Platform.OS === 'web') {
            // Web doesn't need permissions for file input
            return true;
        }
        
        try {
            const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
            const status = permission.status;
            const accessPrivileges = (permission as { accessPrivileges?: string }).accessPrivileges;
            logger.debug('Media library permission status', { status, accessPrivileges });
            
            // Handle iOS Limited Photo Library access cleanly — PHPicker can still return selected videos/photos.
            if (status === 'granted' || (status as string) === 'limited' || accessPrivileges === 'limited' || accessPrivileges === 'all') {
                return true;
            }
            
            // Handle Expo Go limitations
            if (status === 'denied') {
                Alert.alert(
                    t('wardrobeVideo.permissionRequired'),
                    t('wardrobeVideo.photoLibraryPermission'),
                    [
                        { text: t('common.cancel'), style: 'cancel' },
                        { text: t('wardrobeVideo.tryAnyway'), onPress: () => logger.debug('User wants to try anyway') }
                    ]
                );
                return false;
            }
            
            logger.warn('Permission not granted', status);
            return false;
        } catch (error) {
            console.error('Permission request error:', error);
            // In Expo Go, sometimes permissions work differently
            return true; // Try anyway
        }
    };

    const pickVideoWeb = () => {
        logger.debug('Web file picker activated');

        // Create a file input element supporting both photos and closet walkthrough videos
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = 'image/*,video/*';
        input.multiple = false;

        input.onchange = async (event) => {
            const file = (event.target as HTMLInputElement).files?.[0];
            if (!file) return;
            logger.debug('Web file selected', { name: file.name, type: file.type, size: file.size });

            const isVideo = file.type.startsWith('video/') || /\.(mp4|mov|m4v|webm|avi|mkv)$/i.test(file.name);
            if (isVideo) {
                const objectUrl = URL.createObjectURL(file);
                try {
                    await analyzeVideo(objectUrl);
                } catch (error) {
                    console.error('Web video processing error:', error);
                    Alert.alert(t('common.error'), t('wardrobeVideo.processFailed'));
                } finally {
                    URL.revokeObjectURL(objectUrl);
                }
                return;
            }

            try {
                // Convert image file to base64
                const base64 = await fileToBase64(file);
                logger.debug('File converted to base64', { length: base64.length });

                // Process as image
                logger.debug('Web: Processing image file');
                await analyzeImage(base64);
            } catch (error) {
                console.error('Web file processing error:', error);
                Alert.alert(t('common.error'), t('wardrobeVideo.processFailed'));
            }
        };

        // Trigger the file picker
        input.click();
    };

    const fileToBase64 = (file: File): Promise<string> => {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => {
                const result = reader.result as string;
                // Remove data URL prefix to get pure base64
                const base64 = result.split(',')[1];
                resolve(base64);
            };
            reader.onerror = reject;
            reader.readAsDataURL(file);
        });
    };

    const pickVideo = async () => {
        logger.debug('pickVideo called', { platform: Platform.OS });
        const hasPermission = await requestPermissions();
        logger.debug('Permission granted', hasPermission);
        if (!hasPermission) return;
        
        if (Platform.OS === 'web') {
            // Web: Use HTML file input
            logger.debug('Web: Using web file picker');
            pickVideoWeb();
            return;
        }
        
        try {
            logger.debug('Native: Attempting to launch image library...');
            
            // Launch library with both images and videos; enable iCloud download on iOS
            // and export 4K HEVC videos at 720p H.264 so frame decoding and offline staging stay fast.
            let result;
            const iosVideoOptions = Platform.OS === 'ios'
                ? {
                    shouldDownloadFromNetwork: true,
                    ...(ImagePicker.VideoExportPreset?.H264_1280x720 !== undefined
                        ? { videoExportPreset: ImagePicker.VideoExportPreset.H264_1280x720 }
                        : {}),
                }
                : {};
            try {
                result = await ImagePicker.launchImageLibraryAsync({
                    mediaTypes: ['images', 'videos'],
                    allowsEditing: false,
                    quality: 1,
                    ...iosVideoOptions,
                });
            } catch (error) {
                console.warn('Modern mediaTypes array failed, trying legacy All mediaTypes:', error);
                const legacyAll = (ImagePicker as any).MediaTypeOptions?.All;
                if (legacyAll !== undefined) {
                    result = await ImagePicker.launchImageLibraryAsync({
                        mediaTypes: legacyAll,
                        allowsEditing: false,
                        quality: 1,
                        ...iosVideoOptions,
                    });
                } else {
                    throw error;
                }
            }
            
            logger.debug('Native: ImagePicker result received', result);
            
            if (!result.canceled && result.assets && result.assets.length > 0) {
                const asset = result.assets[0];
                logger.debug('Native: Selected asset details', {
                    uri: asset.uri,
                    fileName: asset.fileName,
                    mimeType: asset.mimeType,
                    duration: asset.duration,
                    type: asset.type
                });
                
                if (asset.uri) {
                    // Determine if video or image based on type, mimeType, duration, or file extension
                    const isVideo =
                        asset.type === 'video' ||
                        Boolean(asset.mimeType?.toLowerCase().includes('video')) ||
                        (typeof asset.duration === 'number' && asset.duration > 0) ||
                        /\.(mp4|mov|m4v|webm|avi|mkv|3gp)$/i.test(asset.fileName || asset.uri);
                    
                    if (isVideo) {
                        logger.debug('Native: Detected video file, analyzing as video');
                        const durationMs =
                            typeof asset.duration === 'number' && asset.duration > 0 ? asset.duration : undefined;
                        lastAttemptRef.current = { type: 'video', uri: asset.uri, ...(durationMs ? { durationMs } : {}) };
                        analyzeVideo(asset.uri, durationMs ? { durationMs } : undefined);
                    } else {
                        logger.debug('Native: Detected image file, analyzing as image');
                        lastAttemptRef.current = { type: 'image', uri: asset.uri };
                        analyzeImage(asset.uri);
                    }
                }
            } else if (result.canceled) {
                logger.debug('Native: User cancelled media selection');
            } else {
                logger.debug('Native: No assets returned from picker');
                if (__DEV__) {
                    Alert.alert(
                        t('wardrobeVideo.noMediaSelected'),
                        t('wardrobeVideo.expoGoLimitation'),
                        [{ text: t('common.ok') }]
                    );
                } else {
                    Alert.alert(t('wardrobeVideo.info'), t('wardrobeVideo.noMediaSelected'));
                }
            }
        } catch (error: any) {
            console.error('Native: Media picker error:', error);
            
            // Provide specific error message for Expo Go limitations
            if (error.message?.includes('media library') || error.message?.includes('permission')) {
                Alert.alert(
                    t('wardrobeVideo.expoGoLimitationTitle'),
                    t('wardrobeVideo.expoGoLimitation'),
                    [{ text: t('common.ok') }]
                );
            } else {
                Alert.alert(t('common.error'), t('wardrobeVideo.pickFailed', { error: error?.message || 'Unknown error' }));
            }
        }
    };

    // Open the selected detection; keep the results available when the editor closes.
    const handleReviewAndSave = (itemIndex = 0) => {
        if (!results || !Number.isInteger(itemIndex) || itemIndex < 0 || itemIndex >= results.detectedItems.length) return;
        
        const selectedItem = results.detectedItems[itemIndex];
        const imgUrl = selectedItem.frameImage || selectedItem.cutoutImage || '';
        
        // Navigate to detail editor with detected data
        navigation.navigate('ClothingDetailEditor', {
            imageUri: imgUrl,
            detectedType: mapCategoryToType(selectedItem.specificType || selectedItem.itemType, selectedItem.section),
            detectedColor: selectedItem.color?.toLowerCase(),
            detectedMaterial: selectedItem.material,
            detectedStyle: selectedItem.style,
            aiConfidence: selectedItem.confidence,
            detectedDescription: selectedItem.description,
            detectedItem: selectedItem,
            ...(results.reviewId && selectedItem.reviewItemId ? { scanReviewId: results.reviewId, scanReviewItemId: selectedItem.reviewItemId } : {}),
        });
    };

    const saveToWardrobe = async () => {
        if (!results || results.detectedItems.length === 0 || isSavingBatch) return;
        const selectedEntries = results.detectedItems
            .map((item, index) => ({
                index,
                item: editedItems[index] ? { ...item, ...editedItems[index] } : item,
            }))
            .filter(entry => selectedIndices.has(entry.index));

        if (selectedEntries.length === 0) {
            Alert.alert(
                t('wardrobeVideo.noSelectionTitle', { defaultValue: 'No Items Selected' }),
                t('wardrobeVideo.noSelectionMessage', { defaultValue: 'Select at least one garment to save to your closet.' })
            );
            return;
        }

        const { user } = useAuthStore.getState();
        if (!user) {
            Alert.alert(t('wardrobeVideo.loginRequired'), t('wardrobeVideo.loginToSave'));
            return;
        }

        const saveRevision = authEvents.getRevision();
        setIsSavingBatch(true);
        setSavingProgress({ done: 0, total: selectedEntries.length });
        const savedReviewItemIds: string[] = [];

        try {
            const { addItem } = useWardrobeStore.getState();

            try {
                await supabase
                    .from('profiles')
                    .upsert(
                        { id: user.id, email: user.email, username: user.username || '' },
                        { onConflict: 'id' }
                    );
            } catch (profileErr) {
                logger.warn('Profile metadata upsert skipped during local save', profileErr);
            }

            let savedCount = 0;
            let bestAnchor: {
                id: string;
                imageUrl?: string;
                name?: string;
                type?: string;
                macroCategory?: string;
                color?: string;
                confidence: number;
            } | null = null;
            for (const { item } of selectedEntries) {
                if (authEvents.getRevision() !== saveRevision) return;
                const imgUrl = preferCutout
                    ? item.cutoutImage || item.frameImage || ''
                    : item.frameImage || item.cutoutImage || '';
                const resolvedColorHex = resolveColorHex(item.color, item.colorHex);
                const resolvedPattern = item.pattern || 'solid';
                const resolvedCategory = resolveWardrobeItemCategory(item.specificType || item.itemType, item.section);
                const subCategory = item.specificType || item.itemType;

                logger.info('Adding item to queue', subCategory);

                await addItem(
                    {
                        userId: user.id,
                        imageUrl: imgUrl,
                        category: resolvedCategory as any,
                        subCategory,
                        primaryColor: item.color,
                        colorHex: resolvedColorHex,
                        pattern: resolvedPattern,
                        material: item.material || '',
                        brand: '',
                        name: item.description || item.productDescription || `${item.color} ${subCategory}`.trim(),
                        seasons: [],
                        occasions: [],
                        detectionConfidence: item.confidence || 0.8,
                    },
                    item.reviewItemId && authEvents.getUserId() === user.id
                        ? { idempotencyId: item.reviewItemId }
                        : undefined
                );

                const storeItems = useWardrobeStore.getState().items;
                const savedItem =
                    (item.reviewItemId ? storeItems.find((existing) => existing.id === item.reviewItemId) : undefined) ||
                    storeItems[0];
                const confidence = item.confidence ?? 0.8;
                if (savedItem && (!bestAnchor || confidence > bestAnchor.confidence)) {
                    bestAnchor = {
                        id: savedItem.id,
                        imageUrl: savedItem.imageUrl,
                        name: savedItem.name,
                        type: savedItem.subCategory || savedItem.category,
                        macroCategory: savedItem.category,
                        color: savedItem.primaryColor,
                        confidence,
                    };
                }

                savedCount += 1;
                setSavingProgress({ done: savedCount, total: selectedEntries.length });
                if (item.reviewItemId) {
                    savedReviewItemIds.push(item.reviewItemId);
                }
            }

            if (authEvents.getRevision() !== saveRevision) return;
            await flushWardrobePersistence();

            if (results.reviewId && savedReviewItemIds.length > 0 && authEvents.getRevision() === saveRevision) {
                try {
                    await acknowledgeSavedScanReviewItems(user.id, savedReviewItemIds);
                } catch (ackError) {
                    logger.warn('Saved items locally; scan-review acknowledgement will retry', ackError);
                }
            }

            void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success).catch(() => {});
            setPostSaveSummary({
                count: savedCount,
                anchorItem: bestAnchor
                    ? {
                          id: bestAnchor.id,
                          imageUrl: bestAnchor.imageUrl,
                          name: bestAnchor.name,
                          type: bestAnchor.type,
                          macroCategory: bestAnchor.macroCategory,
                          color: bestAnchor.color,
                      }
                    : null,
            });
        } catch (error: any) {
            if (authEvents.getRevision() !== saveRevision) return;
            if (savedReviewItemIds.length > 0) {
                await flushWardrobePersistence().catch(() => undefined);
                if (results.reviewId && authEvents.getRevision() === saveRevision) {
                    await acknowledgeSavedScanReviewItems(user.id, savedReviewItemIds).catch(() => undefined);
                }
            }
            if (error?.code === 'WARDROBE_LIMIT_REACHED') {
                Alert.alert(
                    t('clothingEditor.wardrobeFull', { defaultValue: 'Wardrobe Limit Reached' }),
                    t('clothingEditor.freePlanLimit', {
                        defaultValue: 'Your current plan allows up to {{limit}} wardrobe items. Upgrade to save more.',
                        limit: error.limit ?? 20,
                    }),
                    [
                        { text: t('clothingEditor.maybeLater', { defaultValue: 'Maybe later' }), style: 'cancel' },
                        {
                            text: t('clothingEditor.upgrade', { defaultValue: 'Upgrade' }),
                            onPress: () => navigation.navigate('Paywall', {
                                triggerFeature: 'wardrobeItems',
                                reason: 'quota_reached',
                            }),
                        },
                    ]
                );
            } else {
                Alert.alert(t('common.error'), t('wardrobeVideo.saveFailed', { error: error?.message || '' }));
            }
        } finally {
            setIsSavingBatch(false);
            setSavingProgress(null);
        }
    };

    const reviewEntries = useMemo(() => {
        if (!results) return [];
        return results.detectedItems.map((item, index) => {
            const displayItem = editedItems[index] ? { ...item, ...editedItems[index] } : item;
            const closetCategory = mapToClosetCategory(displayItem.itemType, displayItem.section);
            const duplicateMatch = findLikelyClosetDuplicate(displayItem, closetItems);
            return { item, index, displayItem, closetCategory, duplicateMatch };
        });
    }, [results, editedItems, closetItems]);

    const categoryCounts = useMemo(() => {
        const counts: Record<'all' | ClosetFilterCategory, number> = {
            all: reviewEntries.length,
            tops: 0,
            bottoms: 0,
            shoes: 0,
            accessories: 0,
        };
        for (const entry of reviewEntries) {
            counts[entry.closetCategory]++;
        }
        return counts;
    }, [reviewEntries]);

    const filteredEntries = useMemo(() => {
        if (activeCategoryFilter === 'all') return reviewEntries;
        return reviewEntries.filter(entry => entry.closetCategory === activeCategoryFilter);
    }, [reviewEntries, activeCategoryFilter]);

    const hasCutouts = useMemo(
        () => reviewEntries.some(entry => Boolean(entry.displayItem.cutoutImage)),
        [reviewEntries]
    );

    const visibleIndices = useMemo(
        () => filteredEntries.map(entry => entry.index),
        [filteredEntries]
    );

    const allVisibleSelected = visibleIndices.length > 0 && visibleIndices.every(idx => selectedIndices.has(idx));

    const toggleItemSelection = (index: number) => {
        setSelectedIndices(prev => {
            const next = new Set(prev);
            if (next.has(index)) next.delete(index);
            else next.add(index);
            return next;
        });
    };

    const toggleSelectAllVisible = () => {
        setSelectedIndices(prev => {
            const next = new Set(prev);
            if (allVisibleSelected) {
                for (const idx of visibleIndices) next.delete(idx);
            } else {
                for (const idx of visibleIndices) next.add(idx);
            }
            return next;
        });
    };

    const selectedCount = useMemo(() => {
        if (!results) return 0;
        let count = 0;
        results.detectedItems.forEach((_, idx) => {
            if (selectedIndices.has(idx)) count++;
        });
        return count;
    }, [results, selectedIndices]);

    const categoryFilterTabs: Array<{ id: 'all' | ClosetFilterCategory; label: string }> = [
        { id: 'all', label: t('closet.all', { defaultValue: 'All' }) },
        { id: 'tops', label: t('closet.tops', { defaultValue: 'Tops' }) },
        { id: 'bottoms', label: t('closet.bottoms', { defaultValue: 'Bottoms' }) },
        { id: 'shoes', label: t('closet.shoes', { defaultValue: 'Shoes' }) },
        { id: 'accessories', label: t('closet.accessories', { defaultValue: 'Accessories' }) },
    ];

    const summaryStats = useMemo(() => {
        const uniqueItems = results?.detectedItems.length ?? 0;
        const duplicatesMerged = results?.digitizationStats?.duplicatesMerged ?? 0;
        const keyframesAnalyzed =
            results?.digitizationStats?.keyframesAnalyzed ??
            (results ? new Set(results.detectedItems.map(item => item.outfitId || 1)).size : 0);
        return { uniqueItems, duplicatesMerged, keyframesAnalyzed };
    }, [results]);

    return (
        <View style={styles.container}>
            {/* Tahoe-style layered background */}
            <LinearGradient colors={GLASS.overlayGradient} style={StyleSheet.absoluteFill} />

            <SafeAreaView style={styles.safeArea}>
                {/* ─── Glass Header ─── */}
                <Animated.View entering={FadeIn.duration(500)} style={styles.headerWrap}>
                    <BlurView intensity={60} tint="light" style={styles.headerBlur}>
                        <TouchableOpacity
                            onPress={() => navigation.goBack()}
                            style={styles.backPill}
                            activeOpacity={0.7}
                        >
                            <Ionicons name="chevron-back" size={20} color={GLASS.textPrimary} />
                        </TouchableOpacity>
                        <ScaledText style={styles.headerTitle}>{t('wardrobeVideo.title')}</ScaledText>
                        <View style={{ width: 36 }} />
                    </BlurView>
                </Animated.View>

                <ScrollView
                    showsVerticalScrollIndicator={false}
                    contentContainerStyle={styles.scrollContent}
                >
                    <PendingScanQueue disabled={analyzing || !!results} />
                    {reviewListOwner.current === reviewOwner && reviewOwner === authEvents.getUserId() && unavailableReviews > 0 && (
                        <ScaledText accessibilityRole="alert" style={{ padding: 16 }}>{t('wardrobeVideo.reviewUnavailable', { count: unavailableReviews })}</ScaledText>
                    )}
                    {(reviewListOwner.current === reviewOwner && reviewOwner === authEvents.getUserId() ? savedReviews : []).map((review, index) => <TouchableOpacity key={review.id} disabled={analyzing}
                        accessibilityRole="button" style={{ padding: 16 }}
                        onPress={() => { if (reviewOwner) void loadScanReview(reviewOwner, review.id).then(result => { if (reviewOwner === authEvents.getUserId()) { queueGate.current.results = result; restoreReview(result); } }).catch(() => { if (reviewOwner === authEvents.getUserId()) Alert.alert(t('common.error'), t('wardrobeVideo.reviewRestoreFailed')); }); }}>
                        <ScaledText>{t('wardrobeVideo.resumeReview', { index: index + 1, count: review.count })}</ScaledText>
                    </TouchableOpacity>)}
                    {/* ─── Hero / Instructions ─── */}
                    {!results && !analyzing && (
                        <Animated.View entering={FadeInDown.springify().damping(20)} style={styles.heroSection}>
                            <Animated.Text entering={FadeIn.delay(100)} style={styles.heroTitle}>
                                {t('wardrobeVideo.digitizeCloset')}
                            </Animated.Text>
                            <Animated.Text entering={FadeIn.delay(200)} style={styles.heroSubtitle}>
                                {t('wardrobeVideo.uploadVideo')}
                            </Animated.Text>

                            {/* Glass steps */}
                            <View style={styles.stepsRow}>
                                <GlassStep icon="videocam-outline" label={t('wardrobeVideo.record')} index={0} />
                                <View style={styles.stepConnector}>
                                    <View style={styles.stepConnectorLine} />
                                </View>
                                <GlassStep icon="sparkles-outline" label={t('wardrobeVideo.analyze')} index={1} />
                                <View style={styles.stepConnector}>
                                    <View style={styles.stepConnectorLine} />
                                </View>
                                <GlassStep icon="shirt-outline" label={t('wardrobeVideo.getItems')} index={2} />
                            </View>
                        </Animated.View>
                    )}

                    {/* ─── Upload CTA ─── */}
                    {!analyzing && !results && (
                        <Animated.View entering={FadeInUp.delay(500).springify().damping(16)} style={{ gap: 14 }}>
                            {error ? (
                                <View style={styles.errorCard}>
                                    <Ionicons name="alert-circle-outline" size={22} color="#B42318" />
                                    <View style={{ flex: 1 }}>
                                        <ScaledText style={styles.errorCardText}>{error}</ScaledText>
                                    </View>
                                    {lastAttemptRef.current ? (
                                        <TouchableOpacity
                                            testID="wardrobe-video-retry-btn"
                                            style={styles.errorRetryBtn}
                                            activeOpacity={0.8}
                                            onPress={() => {
                                                const attempt = lastAttemptRef.current;
                                                if (!attempt) return;
                                                Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                                if (attempt.type === 'video') {
                                                    void analyzeVideo(attempt.uri, attempt.durationMs ? { durationMs: attempt.durationMs } : undefined);
                                                } else {
                                                    void analyzeImage(attempt.uri);
                                                }
                                            }}
                                        >
                                            <ScaledText style={styles.errorRetryText}>
                                                {t('wardrobeVideo.retry', { defaultValue: 'Try Again' })}
                                            </ScaledText>
                                        </TouchableOpacity>
                                    ) : null}
                                </View>
                            ) : null}
                            <TouchableOpacity
                                testID="wardrobe-video-record-btn"
                                style={styles.recordCard}
                                onPress={() => {
                                    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium);
                                    navigation.navigate('Camera', { initialMode: 'video' });
                                }}
                                activeOpacity={0.85}
                            >
                                <LinearGradient
                                    colors={[GLASS.accent, '#5856D6']}
                                    start={{ x: 0, y: 0 }}
                                    end={{ x: 1, y: 1 }}
                                    style={styles.recordGradient}
                                >
                                    <View style={styles.recordIconCircle}>
                                        <Ionicons name="videocam" size={26} color="#fff" />
                                    </View>
                                    <View style={{ flex: 1 }}>
                                        <ScaledText style={styles.recordTitle}>
                                            {t('wardrobeVideo.recordVideo', { defaultValue: 'Record Closet Video' })}
                                        </ScaledText>
                                        <ScaledText style={styles.recordSubtitle}>
                                            {t('wardrobeVideo.recordVideoDesc', { defaultValue: 'Pan slowly across your rack in 15–60s' })}
                                        </ScaledText>
                                    </View>
                                    <Ionicons name="chevron-forward" size={20} color="rgba(255,255,255,0.85)" />
                                </LinearGradient>
                            </TouchableOpacity>

                            <TouchableOpacity
                                style={styles.uploadCard}
                                onPress={pickVideo}
                                activeOpacity={0.85}
                            >
                                <BlurView intensity={25} tint="light" style={styles.uploadBlur}>
                                    <LinearGradient
                                        colors={['rgba(0,122,255,0.08)', 'rgba(0,122,255,0.02)']}
                                        style={StyleSheet.absoluteFill}
                                    />
                                    <View style={styles.uploadIconContainer}>
                                        <LinearGradient
                                            colors={[GLASS.accent, '#5856D6']}
                                            start={{ x: 0, y: 0 }}
                                            end={{ x: 1, y: 1 }}
                                            style={styles.uploadIconGradient}
                                        >
                                            <Ionicons name="images-outline" size={32} color="#fff" />
                                        </LinearGradient>
                                    </View>
                                    <ScaledText style={styles.uploadTitle}>{t('wardrobeVideo.selectGallery')}</ScaledText>
                                    <ScaledText style={styles.uploadSubtitle}>
                                        {t('wardrobeVideo.chooseVideoOrPhoto', { defaultValue: 'Choose a video or photo from your device' })}
                                    </ScaledText>
                                </BlurView>
                            </TouchableOpacity>
                        </Animated.View>
                    )}

                    {/* ─── Analyzing State ─── */}
                    {analyzing && (
                        <Animated.View entering={FadeIn.duration(600)} style={styles.analyzingContainer}>
                            <LiquidGlassSpinner />
                            <Animated.Text entering={FadeIn.delay(300)} style={styles.analyzingTitle}>
                                {progress}
                            </Animated.Text>
                            <Animated.Text entering={FadeIn.delay(500)} style={styles.analyzingSubtext}>
                                {t('wardrobeVideo.analyzingVideo')}
                            </Animated.Text>
                            <TouchableOpacity
                                testID="wardrobe-video-cancel-btn"
                                style={styles.cancelAnalyzingBtn}
                                onPress={() => {
                                    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                    reset();
                                }}
                                activeOpacity={0.75}
                                accessibilityRole="button"
                            >
                                <ScaledText style={styles.cancelAnalyzingText}>
                                    {t('wardrobeVideo.cancel', { defaultValue: 'Cancel' })}
                                </ScaledText>
                            </TouchableOpacity>
                        </Animated.View>
                    )}

                    {/* ─── Results ─── */}
                    {results && !analyzing && (
                        <Animated.View entering={FadeIn.duration(400)} style={styles.resultsContainer}>
                            {/* Results header */}
                            <View style={styles.resultsHeader}>
                                <View>
                                    <ScaledText style={styles.resultsTitle}>{t('wardrobeVideo.analysisComplete')}</ScaledText>
                                    <ScaledText style={styles.resultsSubtitle}>
                                        {t('wardrobeVideo.foundItems', { count: results.detectedItems.length })}
                                    </ScaledText>
                                </View>
                                <TouchableOpacity
                                    style={styles.retryPill}
                                    onPress={() => { reset(); pickVideo(); }}
                                    activeOpacity={0.7}
                                >
                                    <BlurView intensity={30} tint="light" style={styles.retryBlur}>
                                        <Ionicons name="refresh" size={18} color={GLASS.accent} />
                                    </BlurView>
                                </TouchableOpacity>
                            </View>

                            {/* Summary stats banner */}
                            <BlurView intensity={35} tint="light" style={styles.statsBanner}>
                                <View style={styles.statCell}>
                                    <ScaledText style={styles.statValue}>{summaryStats.uniqueItems}</ScaledText>
                                    <ScaledText style={styles.statLabel}>
                                        {t('wardrobeVideo.uniqueItemsLabel', { defaultValue: 'Unique Items' })}
                                    </ScaledText>
                                </View>
                                <View style={styles.statDivider} />
                                <View style={styles.statCell}>
                                    <ScaledText style={styles.statValue}>{summaryStats.duplicatesMerged}</ScaledText>
                                    <ScaledText style={styles.statLabel}>
                                        {t('wardrobeVideo.duplicatesMergedLabel', { defaultValue: 'Duplicates Merged' })}
                                    </ScaledText>
                                </View>
                                <View style={styles.statDivider} />
                                <View style={styles.statCell}>
                                    <ScaledText style={styles.statValue}>{summaryStats.keyframesAnalyzed}</ScaledText>
                                    <ScaledText style={styles.statLabel}>
                                        {t('wardrobeVideo.keyframesAnalyzedLabel', { defaultValue: 'Keyframes' })}
                                    </ScaledText>
                                </View>
                            </BlurView>

                            {/* Category filter pills */}
                            <ScrollView
                                horizontal
                                showsHorizontalScrollIndicator={false}
                                contentContainerStyle={styles.filterPillsRow}
                                style={styles.filterPillsScroll}
                            >
                                {categoryFilterTabs.map(tab => {
                                    const active = activeCategoryFilter === tab.id;
                                    const count = categoryCounts[tab.id];
                                    return (
                                        <TouchableOpacity
                                            key={tab.id}
                                            style={[styles.filterPill, active && styles.filterPillActive]}
                                            onPress={() => setActiveCategoryFilter(tab.id)}
                                            activeOpacity={0.8}
                                            accessibilityRole="button"
                                            accessibilityState={{ selected: active }}
                                        >
                                            <ScaledText style={[styles.filterPillText, active && styles.filterPillTextActive]}>
                                                {`${tab.label} (${count})`}
                                            </ScaledText>
                                        </TouchableOpacity>
                                    );
                                })}
                            </ScrollView>

                            {/* Selection & Cutout/Crop Toolbar */}
                            <View style={styles.reviewToolbar}>
                                <TouchableOpacity
                                    style={styles.selectAllPill}
                                    onPress={toggleSelectAllVisible}
                                    activeOpacity={0.75}
                                    accessibilityRole="button"
                                >
                                    <Ionicons
                                        name={allVisibleSelected ? 'checkbox' : 'square-outline'}
                                        size={18}
                                        color={GLASS.accent}
                                    />
                                    <ScaledText style={styles.selectAllText}>
                                        {allVisibleSelected
                                            ? t('wardrobeVideo.deselectAll', { defaultValue: 'Deselect All' })
                                            : t('wardrobeVideo.selectAll', { defaultValue: 'Select All' })}
                                    </ScaledText>
                                </TouchableOpacity>

                                {hasCutouts && (
                                    <View style={styles.previewModeToggle}>
                                        <TouchableOpacity
                                            style={[styles.previewModeBtn, preferCutout && styles.previewModeBtnActive]}
                                            onPress={() => setPreferCutout(true)}
                                            activeOpacity={0.8}
                                        >
                                            <ScaledText style={[styles.previewModeText, preferCutout && styles.previewModeTextActive]}>
                                                {t('wardrobeVideo.cutoutView', { defaultValue: 'Cutout' })}
                                            </ScaledText>
                                        </TouchableOpacity>
                                        <TouchableOpacity
                                            style={[styles.previewModeBtn, !preferCutout && styles.previewModeBtnActive]}
                                            onPress={() => setPreferCutout(false)}
                                            activeOpacity={0.8}
                                        >
                                            <ScaledText style={[styles.previewModeText, !preferCutout && styles.previewModeTextActive]}>
                                                {t('wardrobeVideo.cropView', { defaultValue: 'Crop' })}
                                            </ScaledText>
                                        </TouchableOpacity>
                                    </View>
                                )}
                            </View>

                            {/* Digitized garment cards */}
                            {filteredEntries.map(({ item, index, displayItem, duplicateMatch }, cardPos) => {
                                const isSelected = selectedIndices.has(index);
                                const swatchHex = resolveColorHex(displayItem.color, displayItem.colorHex);
                                const previewUri = preferCutout
                                    ? displayItem.cutoutImage || displayItem.frameImage
                                    : displayItem.frameImage || displayItem.cutoutImage;
                                const titleLabel = displayItem.specificType || displayItem.itemType;
                                const detailParts = [
                                    displayItem.color,
                                    displayItem.pattern && displayItem.pattern !== 'solid' ? displayItem.pattern : '',
                                    displayItem.material || '',
                                ].filter(Boolean);

                                return (
                                    <Animated.View
                                        key={`${index}-${displayItem.trackId ?? 'item'}`}
                                        entering={FadeInDown.delay(Math.min(cardPos, 10) * 45).springify().damping(20)}
                                    >
                                        <View style={[styles.resultCard, isSelected && styles.resultCardSelected]}>
                                            <BlurView intensity={25} tint="light" style={styles.resultCardBlur}>
                                                {/* Multi-select checkbox */}
                                                <TouchableOpacity
                                                    style={styles.checkboxHit}
                                                    onPress={() => toggleItemSelection(index)}
                                                    activeOpacity={0.7}
                                                    accessibilityRole="checkbox"
                                                    accessibilityState={{ checked: isSelected }}
                                                    accessibilityLabel={`${t('wardrobeVideo.selectItem', { defaultValue: 'Select item' })} ${titleLabel}`}
                                                >
                                                    <Ionicons
                                                        name={isSelected ? 'checkbox' : 'square-outline'}
                                                        size={22}
                                                        color={isSelected ? GLASS.accent : GLASS.textSecondary}
                                                    />
                                                </TouchableOpacity>

                                                {/* Card main tap opens full ClothingDetailEditor */}
                                                <TouchableOpacity
                                                    style={styles.resultMainTap}
                                                    accessibilityRole="button"
                                                    accessibilityLabel={`${t('wardrobeVideo.reviewSave')}: ${displayItem.itemType}, ${displayItem.color}`}
                                                    onPress={() => handleReviewAndSave(results.detectedItems.indexOf(item))}
                                                    activeOpacity={0.85}
                                                >
                                                    {/* Cutout / Crop thumbnail */}
                                                    <View style={styles.resultIconWrap}>
                                                        {previewUri ? (
                                                            <View style={styles.resultThumbFrame}>
                                                                <Image
                                                                    source={{ uri: previewUri }}
                                                                    style={styles.resultThumb}
                                                                    resizeMode="cover"
                                                                />
                                                            </View>
                                                        ) : (
                                                            <View style={[styles.resultIconBg, { backgroundColor: swatchHex }]}>
                                                                <Ionicons
                                                                    name={
                                                                        displayItem.position === 'upper' ? 'shirt' :
                                                                            displayItem.position === 'lower' ? 'layers' :
                                                                                displayItem.position === 'feet' ? 'footsteps' : 'shirt'
                                                                    }
                                                                    size={18}
                                                                    color="#fff"
                                                                />
                                                            </View>
                                                        )}
                                                    </View>

                                                    {/* Item info */}
                                                    <View style={styles.resultInfo}>
                                                        <View style={styles.resultTitleRow}>
                                                            <ScaledText style={styles.resultType} numberOfLines={1}>
                                                                {titleLabel}
                                                            </ScaledText>
                                                            <View
                                                                style={[styles.colorDot, { backgroundColor: swatchHex }]}
                                                                accessibilityLabel={displayItem.color || swatchHex}
                                                            />
                                                        </View>
                                                        <ScaledText style={styles.resultDetails} numberOfLines={1}>
                                                            {detailParts.join(' · ')}
                                                        </ScaledText>

                                                        {(Boolean(displayItem.framesDetected && displayItem.framesDetected > 0) || Boolean(duplicateMatch)) && (
                                                            <View style={styles.metaPillsRow}>
                                                                {Boolean(displayItem.framesDetected && displayItem.framesDetected > 0) && (
                                                                    <View style={styles.framesPill}>
                                                                        <Ionicons name="videocam-outline" size={11} color={GLASS.accent} />
                                                                        <ScaledText style={styles.framesPillText}>
                                                                            {displayItem.framesDetected === 1
                                                                                ? t('wardrobeVideo.seenInOneFrame', { defaultValue: 'Seen in 1 frame' })
                                                                                : t('wardrobeVideo.seenInFrames', {
                                                                                    defaultValue: 'Seen in {{count}} frames',
                                                                                    count: displayItem.framesDetected,
                                                                                })}
                                                                        </ScaledText>
                                                                    </View>
                                                                )}
                                                                {Boolean(duplicateMatch) && (
                                                                    <View style={styles.duplicatePill}>
                                                                        <Ionicons name="warning-outline" size={11} color="#B25E00" />
                                                                        <ScaledText style={styles.duplicatePillText}>
                                                                            {t('wardrobeVideo.likelyInCloset', { defaultValue: 'Similar in closet' })}
                                                                        </ScaledText>
                                                                    </View>
                                                                )}
                                                            </View>
                                                        )}
                                                    </View>
                                                </TouchableOpacity>

                                                {/* Quick edit button */}
                                                <TouchableOpacity
                                                    style={styles.quickEditBtn}
                                                    onPress={() => setCorrectionModal({ visible: true, item: displayItem, index })}
                                                    activeOpacity={0.7}
                                                    accessibilityRole="button"
                                                    accessibilityLabel={t('wardrobeVideo.quickEdit', { defaultValue: 'Quick edit category' })}
                                                >
                                                    <Ionicons name="pencil" size={15} color={GLASS.accent} />
                                                </TouchableOpacity>
                                            </BlurView>
                                        </View>
                                    </Animated.View>
                                );
                            })}

                            {/* Correction Modal */}
                            <CorrectionModal
                                visible={correctionModal.visible}
                                onClose={() => setCorrectionModal({ visible: false, item: null, index: -1 })}
                                originalType={correctionModal.item?.itemType || ''}
                                category={correctionModal.item?.position || 'upper_clothes'}
                                confidence={correctionModal.item?.confidence || 0.5}
                                onCorrected={(newType: string) => {
                                    if (results && correctionModal.index >= 0) {
                                        const idx = correctionModal.index;
                                        setEditedItems(prev => ({
                                            ...prev,
                                            [idx]: {
                                                ...(prev[idx] || {}),
                                                itemType: newType,
                                                specificType: newType,
                                            },
                                        }));
                                    }
                                }}
                            />

                            {/* Save Selected Button — Liquid Glass Dark */}
                            <Animated.View entering={FadeInUp.delay(250).springify().damping(16)}>
                                <TouchableOpacity
                                    style={[styles.saveButton, (selectedCount === 0 || isSavingBatch) && styles.saveButtonDisabled]}
                                    onPress={saveToWardrobe}
                                    disabled={selectedCount === 0 || isSavingBatch}
                                    activeOpacity={0.85}
                                >
                                    <LinearGradient
                                        colors={['#1C1C1E', '#2C2C2E']}
                                        start={{ x: 0, y: 0 }}
                                        end={{ x: 1, y: 1 }}
                                        style={styles.saveGradient}
                                    >
                                        {isSavingBatch ? (
                                            <ActivityIndicator size="small" color="#fff" style={{ marginRight: 10 }} />
                                        ) : null}
                                        <ScaledText style={styles.saveText}>
                                            {isSavingBatch && savingProgress
                                                ? t('wardrobeVideo.savingProgress', {
                                                      defaultValue: 'Saving {{done}} / {{total}}…',
                                                      done: savingProgress.done,
                                                      total: savingProgress.total,
                                                  })
                                                : t('wardrobeVideo.saveSelected', {
                                                      defaultValue: 'Save Selected ({{count}})',
                                                      count: selectedCount,
                                                  })}
                                        </ScaledText>
                                        <View style={styles.saveArrow}>
                                            <Ionicons name="checkmark" size={18} color="#fff" />
                                        </View>
                                    </LinearGradient>
                                </TouchableOpacity>
                            </Animated.View>
                        </Animated.View>
                    )}
                </ScrollView>
            </SafeAreaView>

            {/* Post-save next-step sheet */}
            <Modal
                visible={postSaveSummary !== null}
                transparent
                animationType="fade"
                onRequestClose={() => {
                    setPostSaveSummary(null);
                    reset();
                }}
            >
                <View style={styles.postSaveOverlay}>
                    <Pressable
                        style={StyleSheet.absoluteFill}
                        onPress={() => {
                            setPostSaveSummary(null);
                            reset();
                        }}
                    />
                    <View style={styles.postSaveCard}>
                        <View style={styles.postSaveHandle} />
                        <View style={styles.postSaveHeader}>
                            {postSaveSummary?.anchorItem?.imageUrl ? (
                                <View style={styles.postSaveThumbWrap}>
                                    <Image
                                        source={{ uri: postSaveSummary.anchorItem.imageUrl }}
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
                                    {t('wardrobeVideo.postSaveTitle', { defaultValue: 'Saved to your closet!' })}
                                </ScaledText>
                                <ScaledText style={styles.postSaveSubtitle}>
                                    {t('wardrobeVideo.postSaveSubtitle', {
                                        defaultValue: '{{count}} item(s) added. Style your new piece into a complete outfit right away.',
                                        count: postSaveSummary?.count ?? 1,
                                    })}
                                </ScaledText>
                            </View>
                        </View>

                        <View style={styles.postSaveActions}>
                            <TouchableOpacity
                                testID="wardrobeVideoStyleNow"
                                style={styles.postSavePrimaryBtn}
                                activeOpacity={0.86}
                                accessibilityRole="button"
                                onPress={() => {
                                    const anchor = postSaveSummary?.anchorItem;
                                    setPostSaveSummary(null);
                                    reset();
                                    navigation.navigate('AIOutfit', anchor?.id ? {
                                        source: 'wardrobe',
                                        baseItemId: anchor.id,
                                        baseItem: {
                                            id: anchor.id,
                                            imageUrl: anchor.imageUrl,
                                            name: anchor.name,
                                            type: anchor.type,
                                            macroCategory: anchor.macroCategory,
                                            color: anchor.color,
                                        },
                                    } : { source: 'wardrobe' });
                                }}
                            >
                                <Ionicons name="sparkles" size={18} color="#FFFFFF" />
                                <ScaledText style={styles.postSavePrimaryText}>
                                    {t('wardrobeVideo.styleThisPiece', { defaultValue: 'Style this piece now' })}
                                </ScaledText>
                            </TouchableOpacity>

                            <TouchableOpacity
                                testID="wardrobeVideoScanAnother"
                                style={styles.postSaveSecondaryBtn}
                                activeOpacity={0.82}
                                accessibilityRole="button"
                                onPress={() => {
                                    setPostSaveSummary(null);
                                    reset();
                                    navigation.navigate('Camera', { initialMode: 'video' });
                                }}
                            >
                                <Ionicons name="videocam-outline" size={18} color="#1C1C1E" />
                                <ScaledText style={styles.postSaveSecondaryText}>
                                    {t('wardrobeVideo.scanAnotherVideo', { defaultValue: 'Scan another video' })}
                                </ScaledText>
                            </TouchableOpacity>

                            <TouchableOpacity
                                testID="wardrobeVideoViewWardrobe"
                                style={styles.postSaveTertiaryBtn}
                                activeOpacity={0.75}
                                accessibilityRole="button"
                                onPress={() => {
                                    setPostSaveSummary(null);
                                    reset();
                                    navigation.navigate('Main', { screen: 'Closet' });
                                }}
                            >
                                <ScaledText style={styles.postSaveTertiaryText}>
                                    {t('wardrobeVideo.viewWardrobe', { defaultValue: 'View Wardrobe' })}
                                </ScaledText>
                            </TouchableOpacity>
                        </View>
                    </View>
                </View>
            </Modal>
        </View>
    );
};

// ─── iOS 26 Tahoe Liquid Glass Styles ───
const styles = StyleSheet.create({
    container: { flex: 1, backgroundColor: '#F2F1F6' },
    safeArea: { flex: 1 },

    // Header
    headerWrap: {
        marginHorizontal: 16,
        marginTop: 4,
        borderRadius: 22,
        overflow: 'hidden',
    },
    headerBlur: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingHorizontal: 14,
        paddingVertical: 12,
        overflow: 'hidden',
        borderRadius: 22,
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },
    backPill: {
        width: 36,
        height: 36,
        borderRadius: 18,
        backgroundColor: GLASS.bgLight,
        alignItems: 'center',
        justifyContent: 'center',
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },
    headerTitle: {
        fontSize: 17,
        fontWeight: '600',
        color: GLASS.textPrimary,
        letterSpacing: -0.2,
    },

    scrollContent: { padding: 20, paddingBottom: 48 },

    // Hero
    heroSection: { marginBottom: 28, alignItems: 'center' },
    heroTitle: {
        fontSize: 30,
        fontWeight: '700',
        color: GLASS.textPrimary,
        marginBottom: 10,
        textAlign: 'center',
        letterSpacing: -0.5,
    },
    heroSubtitle: {
        fontSize: 16,
        color: GLASS.textSecondary,
        textAlign: 'center',
        lineHeight: 23,
        marginBottom: 32,
        paddingHorizontal: 12,
    },

    // Steps
    stepsRow: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        width: '100%',
    },
    stepItem: { alignItems: 'center' },
    stepGlass: {
        width: 56,
        height: 56,
        borderRadius: 28,
        overflow: 'hidden',
        alignItems: 'center',
        justifyContent: 'center',
        borderWidth: 0.5,
        borderColor: GLASS.border,
        marginBottom: 8,
    },
    stepIconGlow: {
        width: 56,
        height: 56,
        borderRadius: 28,
        backgroundColor: GLASS.accentLight,
        alignItems: 'center',
        justifyContent: 'center',
    },
    stepLabel: {
        fontSize: 12,
        fontWeight: '600',
        color: GLASS.accent,
        letterSpacing: 0.2,
    },
    stepConnector: {
        width: 28,
        alignItems: 'center',
        justifyContent: 'center',
        marginBottom: 22,
    },
    stepConnectorLine: {
        width: 28,
        height: 1.5,
        backgroundColor: 'rgba(0,122,255,0.2)',
        borderRadius: 1,
    },

    // Upload CTA
    errorCard: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 10,
        paddingHorizontal: 14,
        paddingVertical: 12,
        borderRadius: 16,
        backgroundColor: 'rgba(254,242,242,0.95)',
        borderWidth: 1,
        borderColor: 'rgba(180,35,24,0.2)',
    },
    errorCardText: {
        fontSize: 13,
        color: '#7A271A',
        lineHeight: 18,
    },
    errorRetryBtn: {
        paddingHorizontal: 12,
        paddingVertical: 7,
        borderRadius: 12,
        backgroundColor: '#B42318',
    },
    errorRetryText: {
        fontSize: 12,
        fontWeight: '700',
        color: '#fff',
    },
    recordCard: {
        width: '100%',
        borderRadius: 22,
        overflow: 'hidden',
        shadowColor: GLASS.accent,
        shadowOffset: { width: 0, height: 8 },
        shadowOpacity: 0.24,
        shadowRadius: 18,
        elevation: 6,
    },
    recordGradient: {
        flexDirection: 'row',
        alignItems: 'center',
        paddingHorizontal: 20,
        paddingVertical: 18,
        gap: 14,
    },
    recordIconCircle: {
        width: 48,
        height: 48,
        borderRadius: 24,
        backgroundColor: 'rgba(255,255,255,0.2)',
        alignItems: 'center',
        justifyContent: 'center',
    },
    recordTitle: {
        fontSize: 17,
        fontWeight: '700',
        color: '#fff',
        marginBottom: 2,
        letterSpacing: -0.2,
    },
    recordSubtitle: {
        fontSize: 13,
        color: 'rgba(255,255,255,0.86)',
    },
    cancelAnalyzingBtn: {
        marginTop: 22,
        paddingHorizontal: 22,
        paddingVertical: 10,
        borderRadius: 18,
        backgroundColor: 'rgba(255,255,255,0.8)',
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },
    cancelAnalyzingText: {
        fontSize: 14,
        fontWeight: '600',
        color: GLASS.textPrimary,
    },
    uploadCard: {
        width: '100%',
        borderRadius: 24,
        overflow: 'hidden',
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 8 },
        shadowOpacity: 0.08,
        shadowRadius: 24,
        elevation: 6,
    },
    uploadBlur: {
        alignItems: 'center',
        justifyContent: 'center',
        padding: 32,
        overflow: 'hidden',
        borderRadius: 24,
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },
    uploadIconContainer: { marginBottom: 18 },
    uploadIconGradient: {
        width: 68,
        height: 68,
        borderRadius: 34,
        alignItems: 'center',
        justifyContent: 'center',
        shadowColor: GLASS.accent,
        shadowOffset: { width: 0, height: 6 },
        shadowOpacity: 0.3,
        shadowRadius: 16,
    },
    uploadTitle: {
        fontSize: 19,
        fontWeight: '600',
        color: GLASS.textPrimary,
        marginBottom: 4,
        letterSpacing: -0.2,
    },
    uploadSubtitle: {
        fontSize: 14,
        color: GLASS.textSecondary,
    },

    // Analyzing state
    analyzingContainer: {
        alignItems: 'center',
        justifyContent: 'center',
        paddingVertical: 60,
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
    analyzingTitle: {
        fontSize: 20,
        fontWeight: '700',
        color: GLASS.textPrimary,
        marginBottom: 8,
        letterSpacing: -0.3,
    },
    analyzingSubtext: {
        fontSize: 14,
        color: GLASS.textSecondary,
        textAlign: 'center',
        lineHeight: 20,
        paddingHorizontal: 32,
    },

    // Results
    resultsContainer: { width: '100%' },
    resultsHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: 24,
    },
    resultsTitle: {
        fontSize: 22,
        fontWeight: '700',
        color: GLASS.textPrimary,
        letterSpacing: -0.3,
    },
    resultsSubtitle: {
        fontSize: 14,
        color: GLASS.textSecondary,
        marginTop: 2,
    },
    retryPill: {
        width: 40,
        height: 40,
        borderRadius: 20,
        overflow: 'hidden',
    },
    retryBlur: {
        flex: 1,
        alignItems: 'center',
        justifyContent: 'center',
        overflow: 'hidden',
        borderRadius: 20,
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },

    // Summary stats banner
    statsBanner: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingVertical: 14,
        paddingHorizontal: 12,
        borderRadius: 20,
        overflow: 'hidden',
        borderWidth: 0.5,
        borderColor: GLASS.border,
        backgroundColor: GLASS.bg,
        marginBottom: 14,
    },
    statCell: {
        flex: 1,
        alignItems: 'center',
    },
    statValue: {
        fontSize: 20,
        fontWeight: '700',
        color: GLASS.textPrimary,
        letterSpacing: -0.3,
    },
    statLabel: {
        fontSize: 11,
        fontWeight: '500',
        color: GLASS.textSecondary,
        marginTop: 2,
        textAlign: 'center',
    },
    statDivider: {
        width: 1,
        height: 26,
        backgroundColor: GLASS.borderSubtle,
    },

    // Category filter pills
    filterPillsScroll: {
        marginBottom: 12,
    },
    filterPillsRow: {
        gap: 8,
        paddingRight: 8,
    },
    filterPill: {
        paddingHorizontal: 14,
        paddingVertical: 8,
        borderRadius: 16,
        backgroundColor: GLASS.bg,
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },
    filterPillActive: {
        backgroundColor: GLASS.accent,
        borderColor: GLASS.accent,
    },
    filterPillText: {
        fontSize: 13,
        fontWeight: '600',
        color: GLASS.textPrimary,
    },
    filterPillTextActive: {
        color: '#fff',
    },

    // Review toolbar
    reviewToolbar: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        marginBottom: 14,
    },
    selectAllPill: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 6,
        paddingHorizontal: 12,
        paddingVertical: 7,
        borderRadius: 14,
        backgroundColor: GLASS.bg,
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },
    selectAllText: {
        fontSize: 13,
        fontWeight: '600',
        color: GLASS.accent,
    },
    previewModeToggle: {
        flexDirection: 'row',
        borderRadius: 14,
        padding: 3,
        backgroundColor: GLASS.bgDark,
        borderWidth: 0.5,
        borderColor: GLASS.border,
    },
    previewModeBtn: {
        paddingHorizontal: 10,
        paddingVertical: 5,
        borderRadius: 11,
    },
    previewModeBtnActive: {
        backgroundColor: '#fff',
    },
    previewModeText: {
        fontSize: 12,
        fontWeight: '600',
        color: GLASS.textSecondary,
    },
    previewModeTextActive: {
        color: GLASS.textPrimary,
    },

    // Result card
    resultCard: {
        marginBottom: 10,
        borderRadius: 18,
        overflow: 'hidden',
        borderWidth: 1,
        borderColor: 'transparent',
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 4 },
        shadowOpacity: 0.04,
        shadowRadius: 12,
        elevation: 2,
    },
    resultCardSelected: {
        borderColor: 'rgba(0, 122, 255, 0.35)',
    },
    resultCardBlur: {
        flexDirection: 'row',
        alignItems: 'center',
        padding: 12,
        overflow: 'hidden',
        borderRadius: 18,
        borderWidth: 0.5,
        borderColor: GLASS.border,
        backgroundColor: GLASS.cardBg,
    },
    checkboxHit: {
        padding: 4,
        marginRight: 8,
    },
    resultMainTap: {
        flex: 1,
        flexDirection: 'row',
        alignItems: 'center',
    },
    resultIconWrap: {
        marginRight: 12,
    },
    resultThumbFrame: {
        width: 54,
        height: 64,
        borderRadius: 12,
        overflow: 'hidden',
        backgroundColor: 'rgba(255, 255, 255, 0.85)',
        borderWidth: 0.5,
        borderColor: GLASS.borderSubtle,
    },
    resultThumb: {
        width: '100%',
        height: '100%',
    },
    resultIconBg: {
        width: 54,
        height: 64,
        borderRadius: 12,
        alignItems: 'center',
        justifyContent: 'center',
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 2 },
        shadowOpacity: 0.1,
        shadowRadius: 6,
    },
    resultInfo: { flex: 1 },
    resultTitleRow: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 6,
        marginBottom: 2,
    },
    resultType: {
        fontSize: 16,
        fontWeight: '600',
        color: GLASS.textPrimary,
        textTransform: 'capitalize',
        letterSpacing: -0.1,
        flexShrink: 1,
    },
    colorDot: {
        width: 11,
        height: 11,
        borderRadius: 5.5,
        borderWidth: 1,
        borderColor: 'rgba(0,0,0,0.16)',
    },
    resultDetails: {
        fontSize: 13,
        color: GLASS.textSecondary,
        textTransform: 'capitalize',
    },
    metaPillsRow: {
        flexDirection: 'row',
        flexWrap: 'wrap',
        gap: 6,
        marginTop: 6,
    },
    framesPill: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 4,
        paddingHorizontal: 8,
        paddingVertical: 3,
        borderRadius: 10,
        backgroundColor: GLASS.accentLight,
    },
    framesPillText: {
        fontSize: 11,
        fontWeight: '600',
        color: GLASS.accent,
    },
    duplicatePill: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 4,
        paddingHorizontal: 8,
        paddingVertical: 3,
        borderRadius: 10,
        backgroundColor: GLASS.warningGlow,
    },
    duplicatePillText: {
        fontSize: 11,
        fontWeight: '600',
        color: '#B25E00',
    },
    quickEditBtn: {
        width: 32,
        height: 32,
        borderRadius: 16,
        backgroundColor: GLASS.accentLight,
        alignItems: 'center',
        justifyContent: 'center',
        marginLeft: 8,
    },

    // Save button
    saveButton: {
        marginTop: 20,
        borderRadius: 20,
        overflow: 'hidden',
        shadowColor: '#000',
        shadowOffset: { width: 0, height: 8 },
        shadowOpacity: 0.18,
        shadowRadius: 20,
        elevation: 10,
    },
    saveButtonDisabled: {
        opacity: 0.45,
    },
    saveGradient: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        paddingVertical: 18,
        borderRadius: 20,
    },
    saveText: {
        fontSize: 16,
        fontWeight: '700',
        color: '#fff',
        marginRight: 10,
        letterSpacing: -0.1,
    },
    saveArrow: {
        width: 28,
        height: 28,
        borderRadius: 14,
        backgroundColor: 'rgba(255,255,255,0.15)',
        alignItems: 'center',
        justifyContent: 'center',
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
        paddingBottom: Platform.OS === 'ios' ? 34 : 24,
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

export default WardrobeVideoScreen;
