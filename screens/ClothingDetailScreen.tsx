import {FitFeedback} from '../components/purchase/FitFeedback';
/**
 * ClothingDetailScreen — View & edit an existing wardrobe item.
 * Navigated to from MyClosetScreen and OutfitInspoScreen with
 * { itemId, fullItem? } route params.
 */

import React, { useState, useCallback, useEffect, useRef } from 'react';
import { View, StyleSheet, TouchableOpacity, ScrollView, Alert, ActivityIndicator } from 'react-native';
import { ScaledText } from '../components/ui/ScaledText';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useNavigation, useRoute, RouteProp } from '@react-navigation/native';
import type { NativeStackNavigationProp } from '@react-navigation/native-stack';
import { Ionicons } from '@expo/vector-icons';
import * as Haptics from 'expo-haptics';
import * as FileSystem from 'expo-file-system/legacy';
import { encode as encodeBase64 } from 'base64-arraybuffer';
import { useTranslation } from 'react-i18next';

import { supabase } from '../lib/supabase';
import useAuthStore from '../store/auth';
import useWardrobeStore from '../store/wardrobeStore';
import { normalizeCategory } from '../src/utils/categoryMapper';
import { authEvents } from '../store/authEvents';
import { saveClothingEdits, saveClothingMediaUpdate } from '../src/services/clothingEditorService';
import { ExternalAIService } from '../src/services/externalAIService';
import { wardrobeMediaReference, wardrobeMediaHeaders } from '../src/services/wardrobeMedia';
import { resolvePendingWardrobeImage } from '../src/services/pendingWardrobeMedia';
import type { ClothingItem, Season, Occasion } from '../src/types/domain';
import type { RootStackParamList } from '../navigation/types';
import { Image } from '../src/components/MediaImage';


// ── Constants ──────────────────────────────────────────────────────────────

const TYPES = [
  { id: 'tops',        label: 'Tops' },
  { id: 'bottoms',     label: 'Bottoms' },
  { id: 'dresses',     label: 'Dresses' },
  { id: 'shoes',       label: 'Shoes' },
  { id: 'accessories', label: 'Accessories' },
  { id: 'outerwear',   label: 'Outerwear' },
  { id: 'sportswear',  label: 'Sportswear' },
  { id: 'homewear',    label: 'Homewear' },
  { id: 'other',       label: 'Other' },
];

const COLORS = [
  { id: 'black',      label: 'Black',      hex: '#1C1C1E' },
  { id: 'white',      label: 'White',      hex: '#FFFFFF' },
  { id: 'grey',       label: 'Grey',       hex: '#8E8E93' },
  { id: 'beige',      label: 'Beige',      hex: '#C7B299' },
  { id: 'cream',      label: 'Cream',      hex: '#FFFDD0' },
  { id: 'brown',      label: 'Brown',      hex: '#8B4513' },
  { id: 'red',        label: 'Red',        hex: '#FF3B30' },
  { id: 'pink',       label: 'Pink',       hex: '#FF6B9D' },
  { id: 'orange',     label: 'Orange',     hex: '#FF9500' },
  { id: 'yellow',     label: 'Yellow',     hex: '#FFCC00' },
  { id: 'green',      label: 'Green',      hex: '#34C759' },
  { id: 'teal',       label: 'Teal',       hex: '#5AC8FA' },
  { id: 'blue',       label: 'Blue',       hex: '#007AFF' },
  { id: 'navy',       label: 'Navy',       hex: '#1B2A4A' },
  { id: 'purple',     label: 'Purple',     hex: '#AF52DE' },
  { id: 'multicolor', label: 'Multi',      hex: '#FF6B6B' },
];

const SEASONS: { id: Season; label: string }[] = [
  { id: 'spring', label: 'Spring' },
  { id: 'summer', label: 'Summer' },
  { id: 'fall',   label: 'Autumn' },
  { id: 'winter', label: 'Winter' },
];

const OCCASIONS: { id: Occasion; label: string; icon: string }[] = [
  { id: 'casual', label: 'Casual',  icon: 'cafe-outline' },
  { id: 'work',   label: 'Work',    icon: 'briefcase-outline' },
  { id: 'formal', label: 'Formal',  icon: 'ribbon-outline' },
  { id: 'sport',  label: 'Sport',   icon: 'fitness-outline' },
  { id: 'date',   label: 'Date',    icon: 'heart-outline' },
  { id: 'travel', label: 'Travel',  icon: 'airplane-outline' },
];

// ── Helpers ────────────────────────────────────────────────────────────────

/** Map a primaryColor label or hex to a COLORS entry id */
const resolveColorId = (item: ClothingItem): string => {
  const label = (item.primaryColor || '').toLowerCase();
  const hex   = (item.colorHex || '').toLowerCase();
  const match = COLORS.find(
    c => c.id === label || c.label.toLowerCase() === label || c.hex.toLowerCase() === hex
  );
  return match?.id ?? 'grey';
};

/** Map a ClothingCategory to a TYPES entry id */
const resolveCategoryId = (item: ClothingItem): string => {
  const subtype = (item.subCategory || '').toLowerCase();
  if (subtype === 'sportswear' || subtype === 'homewear') return subtype;
  const category = normalizeCategory(item.category);
  const ids: Record<string, string> = { top: 'tops', bottom: 'bottoms', dress: 'dresses', shoes: 'shoes', accessory: 'accessories', outerwear: 'outerwear', other: 'other' };
  return ids[category] ?? 'other';
};

const readDetailImageBase64 = async (uri: string): Promise<string> => {
  if (!uri) throw new Error('Missing image URI');
  if (/^data:/i.test(uri)) return uri;
  if (/^https?:\/\//i.test(uri)) {
    const ref = wardrobeMediaReference(uri);
    let downloadUrl = uri;
    let headers: Record<string, string> | undefined;
    if (ref) {
      let session = useAuthStore.getState().session;
      if (!session?.access_token) {
        const { data } = await supabase.auth.getSession();
        session = data.session;
      }
      const owner = session?.user?.id;
      const token = session?.access_token;
      if (!owner || !token || ref.owner !== owner || !authEvents.canApplyToUser(owner)) {
        throw new Error('Signed-in account required');
      }
      downloadUrl = ref.canonicalUrl;
      headers = wardrobeMediaHeaders(ref.canonicalUrl, owner, token);
    }
    if (FileSystem.cacheDirectory && typeof FileSystem.downloadAsync === 'function') {
      const cacheRoot = FileSystem.cacheDirectory.endsWith('/') ? FileSystem.cacheDirectory : `${FileSystem.cacheDirectory}/`;
      const extMatch = downloadUrl.split(/[?#]/)[0].match(/\.(jpg|jpeg|png|webp|heic|heif)$/i);
      const ext = extMatch ? extMatch[1].toLowerCase() : 'jpg';
      const tempFile = `${cacheRoot}detail-enhance-src-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.${ext}`;
      try {
        const downloaded = await FileSystem.downloadAsync(downloadUrl, tempFile, headers ? { headers } : undefined);
        if (downloaded.status && downloaded.status >= 400) {
          throw new Error(`Image download failed (${downloaded.status})`);
        }
        const b64 = await FileSystem.readAsStringAsync(downloaded.uri || tempFile, { encoding: 'base64' });
        if (!b64) throw new Error('Empty image data');
        return b64;
      } finally {
        if (typeof FileSystem.deleteAsync === 'function') {
          await FileSystem.deleteAsync(tempFile, { idempotent: true }).catch(() => undefined);
        }
      }
    }
    const response = await fetch(downloadUrl, headers ? { headers } : undefined);
    if (!response.ok) throw new Error(`Image fetch failed (${response.status})`);
    return encodeBase64(await response.arrayBuffer());
  }
  const owner = authEvents.getUserId();
  const resolved = owner ? (resolvePendingWardrobeImage(uri, owner) || uri) : uri;
  const b64 = await FileSystem.readAsStringAsync(resolved, { encoding: 'base64' });
  if (!b64) throw new Error('Empty image data');
  return b64;
};

const persistDetailEnhancedPreview = async (
  dataUrl: string,
  mimeType?: 'image/jpeg' | 'image/png'
): Promise<{ uri: string; isTempCacheFile: boolean }> => {
  const match = dataUrl.match(/^data:(image\/[a-z0-9.+-]+);base64,([\s\S]+)$/i);
  const resolvedMime = (match?.[1] || mimeType || 'image/jpeg').toLowerCase();
  const ext = resolvedMime === 'image/png' ? 'png' : 'jpg';
  const base64Body = (match ? match[2] : dataUrl).trim();
  const canonicalDataUrl = dataUrl.startsWith('data:')
    ? dataUrl
    : `data:${resolvedMime};base64,${base64Body}`;
  if (FileSystem.cacheDirectory && typeof FileSystem.writeAsStringAsync === 'function' && base64Body) {
    const cacheRoot = FileSystem.cacheDirectory.endsWith('/') ? FileSystem.cacheDirectory : `${FileSystem.cacheDirectory}/`;
    const fileUri = `${cacheRoot}detail-enhanced-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.${ext}`;
    try {
      await FileSystem.writeAsStringAsync(fileUri, base64Body, { encoding: 'base64' });
      return { uri: fileUri, isTempCacheFile: true };
    } catch {
      // Fall back to data URL directly.
    }
  }
  return { uri: canonicalDataUrl, isTempCacheFile: false };
};

// ── Component ──────────────────────────────────────────────────────────────

type RouteProps = RouteProp<RootStackParamList, 'ClothingDetail'>;

const ClothingDetailScreen: React.FC = () => {
  const navigation = useNavigation<NativeStackNavigationProp<RootStackParamList>>();
  const route      = useRoute<RouteProps>();
  const { t }      = useTranslation();

  const { itemId, fullItem: routeItem } = route.params ?? {};

  // Prefer store item so edits from other screens are reflected
  const storeItem = useWardrobeStore(s => s.items.find(i => i.id === itemId));
  const item: ClothingItem | undefined = storeItem ?? (routeItem as ClothingItem | undefined);

  // ── Guard: item not found ─────────────────────────────────────────────
  if (!item) {
    return (
      <SafeAreaView style={styles.container}>
        <View style={styles.centered}>
          <Ionicons name="alert-circle-outline" size={48} color="#8E8E93" />
          <ScaledText style={styles.notFoundText}>{t('clothingDetail.notFound')}</ScaledText>
          <TouchableOpacity style={styles.backButton} onPress={() => navigation.goBack()}>
            <ScaledText style={styles.backButtonText}>{t('common.goBack')}</ScaledText>
          </TouchableOpacity>
        </View>
      </SafeAreaView>
    );
  }

  return <ClothingDetailContent key={item.id} item={item} />;
};

const ClothingDetailContent: React.FC<{ item: ClothingItem }> = ({ item }) => {
  const navigation = useNavigation<NativeStackNavigationProp<RootStackParamList>>();
  const { t } = useTranslation();
  const updateItemInStore = useWardrobeStore(s => s.updateItem);
  const removeItemFromStore = useWardrobeStore(s => s.removeItem);
  const toggleFavoriteInStore = useWardrobeStore(s => s.toggleFavorite);

  // ── Edit state ────────────────────────────────────────────────────────
  const [isEditing,  setIsEditing]  = useState(false);
  const [isSaving,   setIsSaving]   = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);

  // ── Enhance photo state ───────────────────────────────────────────────
  const [enhancedImageUri, setEnhancedImageUri] = useState<string | null>(null);
  const [useEnhanced, setUseEnhanced] = useState(false);
  const [isEnhancing, setIsEnhancing] = useState(false);
  const [isSavingEnhanced, setIsSavingEnhanced] = useState(false);
  const [enhanceError, setEnhanceError] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const enhanceInFlight = useRef(false);
  const saveEnhancedInFlight = useRef(false);
  const tempEnhancedFilesRef = useRef<string[]>([]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (!saveEnhancedInFlight.current && typeof FileSystem.deleteAsync === 'function') {
        for (const tempUri of tempEnhancedFilesRef.current) {
          void FileSystem.deleteAsync(tempUri, { idempotent: true }).catch(() => undefined);
        }
      }
    };
  }, []);

  const [selectedType,     setSelectedType]     = useState(() => item ? resolveCategoryId(item) : 'other');
  const [selectedColor,    setSelectedColor]     = useState(() => item ? resolveColorId(item) : 'grey');
  const [selectedSeasons,  setSelectedSeasons]   = useState<Season[]>(() => item?.seasons ?? []);
  const [selectedOccasions, setSelectedOccasions] = useState<Occasion[]>(() => item?.occasions ?? []);

  // ── Handlers ──────────────────────────────────────────────────────────

  const handleFavorite = useCallback(() => {
    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    toggleFavoriteInStore(item.id);
  }, [item.id, toggleFavoriteInStore]);

  const handleDelete = useCallback(() => {
    Alert.alert(
      'Remove Item',
      'Remove this item from your wardrobe? This cannot be undone.',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Remove',
          style: 'destructive',
          onPress: async () => {
            setIsDeleting(true);
            try {
              await removeItemFromStore(item.id);
              navigation.goBack();
            } catch {
              Alert.alert('Error', 'Failed to remove item. Please try again.');
            } finally {
              setIsDeleting(false);
            }
          },
        },
      ]
    );
  }, [item.id, navigation, removeItemFromStore]);

  const toggleSeason = useCallback((season: Season) => {
    Haptics.selectionAsync();
    setSelectedSeasons(prev =>
      prev.includes(season) ? prev.filter(s => s !== season) : [...prev, season]
    );
  }, []);

  const toggleOccasion = useCallback((occasion: Occasion) => {
    Haptics.selectionAsync();
    setSelectedOccasions(prev =>
      prev.includes(occasion) ? prev.filter(o => o !== occasion) : [...prev, occasion]
    );
  }, []);

  const handleSave = useCallback(async () => {
    if (isSaving) return;
    const revision = authEvents.getRevision();
    setIsSaving(true);
    const colorData = COLORS.find(c => c.id === selectedColor) ?? COLORS[2];
    const updates: Partial<ClothingItem> = {
      ...(selectedType !== resolveCategoryId(item) ? {
        category: selectedType === 'sportswear' || selectedType === 'homewear' ? item.category : normalizeCategory(selectedType),
        subCategory: selectedType,
      } : {}),
      primaryColor: colorData.label,
      colorHex:     colorData.hex,
      seasons:      selectedSeasons,
      occasions:    selectedOccasions,
    };
    try {
      const saved = await saveClothingEdits(item.id, updates);
      if (revision !== authEvents.getRevision()) return;
      if (saved?.id !== item.id) throw new Error('Item save was not confirmed');
      updateItemInStore(item.id, updates);
      Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
      setIsEditing(false);
    } catch {
      Alert.alert(t('common.error'), t('clothingEditor.failedToSaveItem'));
    } finally {
      setIsSaving(false);
    }
  }, [item, isSaving, selectedType, selectedColor, selectedSeasons, selectedOccasions, updateItemInStore, t]);

  const handleEditToggle = useCallback(() => {
    if (isEditing) {
      // Discard — reset to current item values
      setSelectedType(resolveCategoryId(item));
      setSelectedColor(resolveColorId(item));
      setSelectedSeasons(item.seasons ?? []);
      setSelectedOccasions(item.occasions ?? []);
    }
    setIsEditing(e => !e);
  }, [isEditing, item]);

  const handleEnhancePhoto = useCallback(async () => {
    if (!item.imageUrl || isEnhancing || enhanceInFlight.current || isSavingEnhanced || saveEnhancedInFlight.current) return;
    enhanceInFlight.current = true;
    setIsEnhancing(true);
    setEnhanceError(null);
    const revision = authEvents.getRevision();
    const canApply = () => mountedRef.current && revision === authEvents.getRevision();
    try {
      const fullBase64 = await readDetailImageBase64(item.imageUrl);
      if (!canApply()) return;
      const result = await ExternalAIService.enhancePhoto(fullBase64, {
        dewrinkle: true,
        backgroundHex: '#FFFFFF',
      });
      if (!canApply()) return;
      if (!result?.success || !result.enhancedImageDataUrl) {
        throw new Error(result?.error || 'enhance_unavailable');
      }
      const persisted = await persistDetailEnhancedPreview(result.enhancedImageDataUrl, result.mimeType);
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
      if (canApply()) setEnhanceError(t('clothingEditor.enhanceFailed'));
    } finally {
      enhanceInFlight.current = false;
      if (canApply()) setIsEnhancing(false);
    }
  }, [item.imageUrl, isEnhancing, isSavingEnhanced, t]);

  const handleDiscardEnhanced = useCallback(() => {
    setEnhancedImageUri(null);
    setUseEnhanced(false);
    setEnhanceError(null);
  }, []);

  const handleSaveEnhancedPhoto = useCallback(async () => {
    if (!enhancedImageUri || !useEnhanced || isSavingEnhanced || saveEnhancedInFlight.current) return;
    saveEnhancedInFlight.current = true;
    setIsSavingEnhanced(true);
    const revision = authEvents.getRevision();
    const canApply = () => mountedRef.current && revision === authEvents.getRevision();
    try {
      const media = await saveClothingMediaUpdate(item.id, enhancedImageUri);
      if (!canApply()) return;
      if (!media || media.id !== item.id || !media.imageUrl) {
        throw new Error('Item media save was not confirmed');
      }
      updateItemInStore(item.id, {
        imageUrl: media.imageUrl,
        thumbnailUrl: media.thumbnailUrl,
      });
      setEnhancedImageUri(null);
      setUseEnhanced(false);
      setEnhanceError(null);
      Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
      Alert.alert(t('clothingEditor.saved'), t('clothingEditor.enhancedPhotoSaved'));
    } catch {
      if (canApply()) Alert.alert(t('common.error'), t('clothingEditor.failedToSaveItem'));
    } finally {
      saveEnhancedInFlight.current = false;
      if (mountedRef.current) setIsSavingEnhanced(false);
    }
  }, [enhancedImageUri, useEnhanced, isSavingEnhanced, item.id, updateItemInStore, t]);

  // ── Derived display values ────────────────────────────────────────────
  const displayColor = COLORS.find(c => c.id === selectedColor);
  const isFavorite   = item.isFavorite;
  const displayImageUri = useEnhanced && enhancedImageUri ? enhancedImageUri : item.imageUrl;

  return (
    <SafeAreaView style={styles.container}>
      {/* Header */}
      <View style={styles.header}>
        <TouchableOpacity onPress={() => navigation.goBack()} style={styles.iconButton}>
          <Ionicons name="chevron-back" size={24} color="#1C1C1E" />
        </TouchableOpacity>

        <ScaledText style={styles.headerTitle} numberOfLines={2}>
          {item.name || item.subCategory || item.category}
        </ScaledText>

        <View style={styles.headerActions}>
          <TouchableOpacity
            onPress={handleFavorite}
            style={styles.iconButton}
            accessibilityRole="button"
            accessibilityLabel={isFavorite ? t('inspo.removeFromSaved') : t('inspo.saveItem')}
            accessibilityState={{ selected: isFavorite }}
            hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
          >
            <Ionicons
              name={isFavorite ? 'heart' : 'heart-outline'}
              size={24}
              color={isFavorite ? '#FF3B30' : '#1C1C1E'}
            />
          </TouchableOpacity>
          <TouchableOpacity onPress={handleEditToggle} disabled={isSaving} accessibilityRole="button" accessibilityLabel={isEditing ? t('common.cancel') : t('clothingDetail.editItem')} style={styles.iconButton}>
            <Ionicons
              name={isEditing ? 'close' : 'create-outline'}
              size={24}
              color="#1C1C1E"
            />
          </TouchableOpacity>
        </View>
      </View>

      <ScrollView
        style={styles.scrollView}
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
      >
        {!isEditing && <FitFeedback ownerId={item.userId} productId={item.id} brand={item.brand} category={item.category} subcategory={item.subCategory} sizeLabel={(item as ClothingItem & {size?:string}).size} />}
        {/* Image */}
        <View style={[styles.imageContainer, useEnhanced && enhancedImageUri ? styles.imageContainerEnhanced : null]}>
          {displayImageUri ? (
            <Image
              source={{ uri: displayImageUri }}
              style={styles.image}
              resizeMode="contain"
            />
          ) : (
            <View style={styles.imagePlaceholder}>
              <Ionicons name="shirt-outline" size={72} color="#C7C7CC" />
            </View>
          )}
        </View>

        {/* Enhance Photo Controls */}
        {!!item.imageUrl && (
          <View style={styles.enhanceSection}>
            {enhancedImageUri ? (
              <>
                <View style={styles.segmentedControl} testID="clothingDetailMediaToggle">
                  <TouchableOpacity
                    testID="clothingDetailUseOriginal"
                    style={[styles.segmentButton, !useEnhanced && styles.segmentButtonActive]}
                    onPress={() => {
                      setUseEnhanced(false);
                      Haptics.selectionAsync();
                    }}
                    disabled={isSavingEnhanced}
                    accessibilityRole="button"
                    accessibilityState={{ selected: !useEnhanced }}
                  >
                    <ScaledText style={[styles.segmentButtonText, !useEnhanced && styles.segmentButtonTextActive]}>
                      {t('clothingEditor.useOriginal')}
                    </ScaledText>
                  </TouchableOpacity>
                  <TouchableOpacity
                    testID="clothingDetailUseEnhanced"
                    style={[styles.segmentButton, useEnhanced && styles.segmentButtonActive]}
                    onPress={() => {
                      setUseEnhanced(true);
                      Haptics.selectionAsync();
                    }}
                    disabled={isSavingEnhanced}
                    accessibilityRole="button"
                    accessibilityState={{ selected: useEnhanced }}
                  >
                    <ScaledText style={[styles.segmentButtonText, useEnhanced && styles.segmentButtonTextActive]}>
                      {t('clothingEditor.useEnhanced')}
                    </ScaledText>
                  </TouchableOpacity>
                </View>

                <View style={styles.enhanceActionRow}>
                  <TouchableOpacity
                    testID="clothingDetailDiscardEnhanced"
                    style={styles.discardEnhancedButton}
                    onPress={handleDiscardEnhanced}
                    disabled={isSavingEnhanced}
                    accessibilityRole="button"
                  >
                    <ScaledText style={styles.discardEnhancedText}>{t('clothingEditor.discardEnhanced')}</ScaledText>
                  </TouchableOpacity>
                  <TouchableOpacity
                    testID="clothingDetailSaveEnhanced"
                    style={[styles.saveEnhancedButton, (!useEnhanced || isSavingEnhanced) && styles.enhanceButtonDisabled]}
                    onPress={handleSaveEnhancedPhoto}
                    disabled={!useEnhanced || isSavingEnhanced}
                    accessibilityRole="button"
                    accessibilityState={{ disabled: !useEnhanced || isSavingEnhanced, busy: isSavingEnhanced }}
                    activeOpacity={0.8}
                  >
                    {isSavingEnhanced ? (
                      <ActivityIndicator size="small" color="#FFFFFF" />
                    ) : (
                      <ScaledText style={styles.saveEnhancedText}>{t('clothingEditor.saveEnhancedPhoto')}</ScaledText>
                    )}
                  </TouchableOpacity>
                </View>
              </>
            ) : (
              <>
                <TouchableOpacity
                  testID="clothingDetailEnhanceButton"
                  style={[styles.enhanceButton, (isEnhancing || isSavingEnhanced) && styles.enhanceButtonDisabled]}
                  onPress={handleEnhancePhoto}
                  disabled={isEnhancing || isSavingEnhanced}
                  accessibilityRole="button"
                  accessibilityState={{ disabled: isEnhancing || isSavingEnhanced, busy: isEnhancing }}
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
              </>
            )}

            {enhanceError ? (
              <ScaledText style={styles.enhanceErrorText} testID="clothingDetailEnhanceError">
                {enhanceError}
              </ScaledText>
            ) : null}
          </View>
        )}

        {/* Stats row */}
        <View style={styles.statsRow}>
          <View style={styles.statItem}>
            <ScaledText style={styles.statValue}>{item.wearCount ?? 0}</ScaledText>
            <ScaledText style={styles.statLabel}>{t('clothingDetail.worn')}</ScaledText>
          </View>
          <View style={styles.statDivider} />
          <View style={styles.statItem}>
            <ScaledText style={styles.statValue}>
              {item.lastWornAt
                ? new Date(item.lastWornAt).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
                : '—'}
            </ScaledText>
            <ScaledText style={styles.statLabel}>{t('clothingDetail.lastWorn')}</ScaledText>
          </View>
          <View style={styles.statDivider} />
          <View style={styles.statItem}>
            <ScaledText style={styles.statValue}>
              {item.detectionConfidence != null
                ? `${Math.round(item.detectionConfidence * 100)}%`
                : '—'}
            </ScaledText>
            <ScaledText style={styles.statLabel}>{t('clothingDetail.aiConfidence')}</ScaledText>
          </View>
        </View>

        {/* Meta chips (read-only) */}
        {!isEditing && (
          <View style={styles.section}>
            <View style={styles.metaRow}>
              {item.brand ? (
                <View style={styles.metaChip}>
                  <ScaledText style={styles.metaChipText}>{item.brand}</ScaledText>
                </View>
              ) : null}
              {item.material ? (
                <View style={styles.metaChip}>
                  <ScaledText style={styles.metaChipText}>{item.material}</ScaledText>
                </View>
              ) : null}
              {item.pattern ? (
                <View style={styles.metaChip}>
                  <ScaledText style={styles.metaChipText}>{item.pattern}</ScaledText>
                </View>
              ) : null}
            </View>
          </View>
        )}

        {/* ── Type ── */}
        <View style={styles.section}>
          <ScaledText style={styles.sectionLabel}>{t('clothingEditor.type')}</ScaledText>
          {isEditing ? (
            <View style={styles.chipGrid}>
              {TYPES.map(type => (
                <TouchableOpacity
                  key={type.id}
                  style={[styles.chip, selectedType === type.id && styles.chipSelected]}
                  onPress={() => { setSelectedType(type.id); Haptics.selectionAsync(); }}
                  activeOpacity={0.7}
                >
                  <ScaledText style={[styles.chipText, selectedType === type.id && styles.chipTextSelected]}>
                    {t(`clothingEditor.types.${type.id}`, { defaultValue: type.label })}
                  </ScaledText>
                </TouchableOpacity>
              ))}
            </View>
          ) : (
            <ScaledText style={styles.valueText}>
              {TYPES.find(t => t.id === selectedType)?.label ?? selectedType}
            </ScaledText>
          )}
        </View>

        {/* ── Colour ── */}
        <View style={styles.section}>
          <ScaledText style={styles.sectionLabel}>{t('clothingEditor.colour')}</ScaledText>
          {isEditing ? (
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              contentContainerStyle={styles.colorRow}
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
                  onPress={() => { setSelectedColor(color.id); Haptics.selectionAsync(); }}
                  activeOpacity={0.7}
                  accessibilityLabel={color.label}
                  accessibilityRole="button"
                  accessibilityState={{ selected: selectedColor === color.id }}
                >
                  {selectedColor === color.id && (
                    <Ionicons
                      name="checkmark"
                      size={16}
                      color={['white', 'cream', 'beige', 'yellow'].includes(color.id) ? '#1C1C1E' : '#FFFFFF'}
                    />
                  )}
                </TouchableOpacity>
              ))}
            </ScrollView>
          ) : (
            <View style={styles.colorDisplay}>
              {displayColor && (
                <View
                  style={[
                    styles.colorSwatch,
                    { backgroundColor: displayColor.hex },
                    ['white', 'cream', 'beige'].includes(displayColor.id) && styles.colorCircleLight,
                  ]}
                />
              )}
              <ScaledText style={styles.valueText}>{displayColor?.label ?? item.primaryColor}</ScaledText>
            </View>
          )}
        </View>

        {/* ── Season ── */}
        <View style={styles.section}>
          <ScaledText style={styles.sectionLabel}>{t('clothingEditor.seasonLabel')}</ScaledText>
          <View style={styles.chipRow}>
            {SEASONS.map(season => {
              const active = selectedSeasons.includes(season.id);
              return (
                <TouchableOpacity
                  key={season.id}
                  style={[styles.chip, active && styles.chipSelected, !isEditing && styles.chipReadOnly]}
                  onPress={() => isEditing && toggleSeason(season.id)}
                  activeOpacity={isEditing ? 0.7 : 1}
                >
                  <ScaledText style={[styles.chipText, active && styles.chipTextSelected]}>
                    {season.label}
                  </ScaledText>
                </TouchableOpacity>
              );
            })}
          </View>
        </View>

        {/* ── Occasions ── */}
        <View style={styles.section}>
          <ScaledText style={styles.sectionLabel}>{t('clothingDetail.occasions')}</ScaledText>
          <View style={styles.chipGrid}>
            {OCCASIONS.map(occ => {
              const active = selectedOccasions.includes(occ.id);
              return (
                <TouchableOpacity
                  key={occ.id}
                  style={[styles.chip, active && styles.chipSelected, !isEditing && styles.chipReadOnly]}
                  onPress={() => isEditing && toggleOccasion(occ.id)}
                  activeOpacity={isEditing ? 0.7 : 1}
                >
                  <Ionicons
                    name={occ.icon as any}
                    size={14}
                    color={active ? '#FFFFFF' : '#636366'}
                    style={{ marginRight: 4 }}
                  />
                  <ScaledText style={[styles.chipText, active && styles.chipTextSelected]}>
                    {occ.label}
                  </ScaledText>
                </TouchableOpacity>
              );
            })}
          </View>
        </View>

        {/* Delete button */}
        <TouchableOpacity
          style={styles.deleteButton}
          onPress={handleDelete}
          disabled={isDeleting}
          activeOpacity={0.7}
        >
          {isDeleting ? (
            <ActivityIndicator size="small" color="#FF3B30" />
          ) : (
            <>
              <Ionicons name="trash-outline" size={18} color="#FF3B30" style={{ marginRight: 6 }} />
              <ScaledText style={styles.deleteButtonText}>{t('clothingDetail.removeFromWardrobe')}</ScaledText>
            </>
          )}
        </TouchableOpacity>

        <View style={{ height: isEditing ? 100 : 32 }} />
      </ScrollView>

      {/* Save bar — only visible in edit mode */}
      {isEditing && (
        <View style={styles.saveBar}>
          <TouchableOpacity
            style={styles.saveButton}
            onPress={handleSave}
            disabled={isSaving}
            activeOpacity={0.8}
          >
            {isSaving ? (
              <ActivityIndicator size="small" color="#FFFFFF" />
            ) : (
              <ScaledText style={styles.saveButtonText}>{t('clothingEditor.save')}</ScaledText>
            )}
          </TouchableOpacity>
        </View>
      )}
    </SafeAreaView>
  );
};

// ── Styles ─────────────────────────────────────────────────────────────────

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#FFFFFF',
  },
  centered: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 32,
  },
  notFoundText: {
    fontSize: 17,
    color: '#636366',
    marginTop: 12,
    marginBottom: 24,
  },
  backButton: {
    backgroundColor: '#1C1C1E',
    paddingVertical: 12,
    paddingHorizontal: 24,
    borderRadius: 24,
  },
  backButtonText: {
    color: '#FFFFFF',
    fontWeight: '600',
    fontSize: 15,
  },
  // Header
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 8,
    paddingVertical: 8,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: '#E5E5EA',
  },
  headerTitle: {
    flex: 1,
    fontSize: 17,
    fontWeight: '600',
    color: '#1C1C1E',
    textAlign: 'center',
    marginHorizontal: 4,
    textTransform: 'capitalize',
  },
  headerActions: {
    flexDirection: 'row',
  },
  iconButton: {
    width: 40,
    height: 40,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 20,
  },
  // Scroll
  scrollView: {
    flex: 1,
  },
  scrollContent: {
    paddingHorizontal: 20,
    paddingTop: 16,
  },
  // Image
  imageContainer: {
    height: 300,
    borderRadius: 20,
    overflow: 'hidden',
    backgroundColor: '#F2F2F7',
    marginBottom: 14,
  },
  imageContainerEnhanced: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E5E5EA',
  },
  image: {
    width: '100%',
    height: '100%',
  },
  imagePlaceholder: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
  },
  enhanceSection: {
    marginBottom: 20,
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
  enhanceButtonDisabled: {
    opacity: 0.55,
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
  enhanceActionRow: {
    flexDirection: 'row',
    gap: 10,
  },
  discardEnhancedButton: {
    paddingVertical: 12,
    paddingHorizontal: 16,
    borderRadius: 14,
    backgroundColor: '#F2F2F7',
    alignItems: 'center',
    justifyContent: 'center',
  },
  discardEnhancedText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#1C1C1E',
  },
  saveEnhancedButton: {
    flex: 1,
    backgroundColor: '#1C1C1E',
    paddingVertical: 12,
    paddingHorizontal: 16,
    borderRadius: 14,
    alignItems: 'center',
    justifyContent: 'center',
  },
  saveEnhancedText: {
    color: '#FFFFFF',
    fontSize: 14,
    fontWeight: '600',
  },
  enhanceErrorText: {
    fontSize: 13,
    color: '#FF3B30',
    textAlign: 'center',
  },
  // Stats
  statsRow: {
    flexDirection: 'row',
    backgroundColor: '#F2F2F7',
    borderRadius: 16,
    paddingVertical: 16,
    marginBottom: 24,
  },
  statItem: {
    flex: 1,
    alignItems: 'center',
  },
  statValue: {
    fontSize: 18,
    fontWeight: '700',
    color: '#1C1C1E',
  },
  statLabel: {
    fontSize: 12,
    color: '#8E8E93',
    marginTop: 2,
  },
  statDivider: {
    width: StyleSheet.hairlineWidth,
    backgroundColor: '#C7C7CC',
    marginVertical: 4,
  },
  // Sections
  section: {
    marginBottom: 24,
  },
  sectionLabel: {
    fontSize: 15,
    fontWeight: '600',
    color: '#1C1C1E',
    marginBottom: 10,
  },
  valueText: {
    fontSize: 15,
    color: '#3C3C43',
    textTransform: 'capitalize',
  },
  // Meta chips (read-only brand/material/pattern)
  metaRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  metaChip: {
    backgroundColor: '#F2F2F7',
    borderRadius: 12,
    paddingHorizontal: 12,
    paddingVertical: 5,
  },
  metaChipText: {
    fontSize: 13,
    color: '#636366',
    textTransform: 'capitalize',
  },
  // Editable chips
  chipRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  chipGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  chip: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 20,
    backgroundColor: '#F2F2F7',
    borderWidth: 1,
    borderColor: '#E5E5EA',
  },
  chipSelected: {
    backgroundColor: '#1C1C1E',
    borderColor: '#1C1C1E',
  },
  chipReadOnly: {
    opacity: 1,
  },
  chipText: {
    fontSize: 14,
    color: '#1C1C1E',
    fontWeight: '500',
  },
  chipTextSelected: {
    color: '#FFFFFF',
    fontWeight: '600',
  },
  // Color
  colorRow: {
    flexDirection: 'row',
    gap: 10,
    paddingVertical: 4,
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
  colorDisplay: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  colorSwatch: {
    width: 28,
    height: 28,
    borderRadius: 14,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.12,
    shadowRadius: 2,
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
  // Save bar
  saveBar: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: 20,
    paddingBottom: 34,
    paddingTop: 12,
    backgroundColor: '#FFFFFF',
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: '#E5E5EA',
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
});

export default ClothingDetailScreen;
