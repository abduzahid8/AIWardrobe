import React, { useCallback } from 'react';
import {
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  TouchableOpacity,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { ScaledText } from './ui/ScaledText';
import { ExpoImage } from '../src/components/MediaImage';
import {
  ImageUnavailablePlaceholder,
  productImageLoadSource,
  usableProductImageUri,
  useProductImageRetry,
} from '../src/components/ProductImageFallback';
import type { BudgetFxSnapshot } from '../src/domain/budgetFx';
import { formatMoney } from '../src/utils/outfitBudget';
import { formatUzsPrice } from '../src/utils/uzsPrice';
import { offerCaveatLabel } from '../src/services/stylingCopy';
import { formatMerchantHost, isSafeHttpUrl } from '../src/utils/outfitResultsLogic';

export interface OutfitItemDetailModalProps {
  visible: boolean;
  item: {
    id?: string;
    name: string;
    brand?: string;
    image?: string;
    imageUrl?: string;
    macroCategory?: string;
    type?: string;
    color?: string;
    isWardrobe?: boolean;
    isShopItem?: boolean;
    shopUrl?: string;
    price?: number;
    currency?: string;
    priceFreshness?: string | null;
    offerVerification?: Record<string, unknown> | null;
  } | null;
  slotLabel: string;
  price?: number;
  priceCurrency?: string;
  displayRates?: BudgetFxSnapshot | null;
  buyUrl?: string;
  showBuyButton: boolean;
  buyLabel: string;
  isLocked?: boolean;
  canSwap?: boolean;
  isSwapping?: boolean;
  onClose: () => void;
  onBuy: (url: string) => void;
  onSwap?: () => void;
}

export const OutfitItemDetailModal: React.FC<OutfitItemDetailModalProps> = ({
  visible,
  item,
  slotLabel,
  price,
  priceCurrency,
  displayRates,
  buyUrl,
  showBuyButton,
  buyLabel,
  isLocked = false,
  canSwap = false,
  isSwapping = false,
  onClose,
  onBuy,
  onSwap,
}) => {
  const { t } = useTranslation();
  const insets = useSafeAreaInsets();

  const rawImage = item ? usableProductImageUri(item.image || item.imageUrl) : '';
  const { phase, activeUri, onImageError, onImageLoad } = useProductImageRetry(
    rawImage,
    visible ? 10000 : 0,
  );
  const photoUnavailable = phase === 'unavailable' || !activeUri;

  const effectiveBuyUrl = buyUrl ?? item?.shopUrl;
  const canOpenBuyUrl = Boolean(showBuyButton && isSafeHttpUrl(effectiveBuyUrl));

  const handleBuyPress = useCallback(() => {
    if (effectiveBuyUrl && isSafeHttpUrl(effectiveBuyUrl)) {
      onBuy(effectiveBuyUrl);
    }
  }, [effectiveBuyUrl, onBuy]);

  const handleSwapPress = useCallback(() => {
    if (!onSwap || isSwapping) return;
    onClose();
    onSwap();
  }, [isSwapping, onClose, onSwap]);

  if (!item) {
    return null;
  }

  const cleanBrand = typeof item.brand === 'string' ? item.brand.trim() : '';
  const cleanName = (typeof item.name === 'string' && item.name.trim()) || item.type || t('common.item', 'Item');
  const resolvedPrice =
    typeof price === 'number' && Number.isFinite(price) && price > 0
      ? price
      : typeof item.price === 'number' && Number.isFinite(item.price) && item.price > 0
        ? item.price
        : undefined;
  const resolvedCurrency = String(priceCurrency || item.currency || '').trim().toUpperCase();
  const isShopPiece = item.isWardrobe !== true || item.isShopItem === true;
  const hasVerifiedPrice =
    isShopPiece && typeof resolvedPrice === 'number' && resolvedPrice > 0 && resolvedCurrency.length > 0;
  const convertedUzs =
    hasVerifiedPrice && resolvedCurrency !== 'UZS' && displayRates
      ? formatUzsPrice(resolvedPrice, resolvedCurrency, displayRates)
      : null;

  const merchantHost = formatMerchantHost(effectiveBuyUrl);
  const offerCaveat = offerCaveatLabel(item);
  const photoUnavailableLabel = t('common.photoUnavailable', 'Photo unavailable');

  return (
    <Modal
      visible={visible}
      transparent
      animationType="slide"
      onRequestClose={onClose}
      statusBarTranslucent
    >
      <View style={styles.overlay}>
        <Pressable
          style={StyleSheet.absoluteFill}
          onPress={onClose}
          accessibilityRole="button"
          accessibilityLabel={t('common.close', 'Close')}
        />
        <View
          style={[
            styles.sheet,
            { paddingBottom: Math.max(insets.bottom, 16) + 12 },
          ]}
        >
          <View style={styles.handle} />

          <View style={styles.headerRow}>
            <ScaledText style={styles.headerTitle}>
              {t('outfitMaker.itemDetailsTitle', 'Piece details')}
            </ScaledText>
            <TouchableOpacity
              onPress={onClose}
              style={styles.closeButton}
              hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
              accessibilityRole="button"
              accessibilityLabel={t('common.close', 'Close')}
            >
              <Ionicons name="close" size={20} color="#0A1931" />
            </TouchableOpacity>
          </View>

          <ScrollView
            style={styles.scroll}
            contentContainerStyle={styles.scrollContent}
            showsVerticalScrollIndicator={false}
            bounces={false}
          >
            <View style={styles.photoFrame}>
              {photoUnavailable ? (
                <ImageUnavailablePlaceholder
                  testID="item-detail-photo-unavailable"
                  label={photoUnavailableLabel}
                  style={styles.photo}
                  iconSize={28}
                />
              ) : (
                <ExpoImage
                  source={productImageLoadSource(activeUri)}
                  style={styles.photo}
                  contentFit="contain"
                  placeholderContentFit="contain"
                  cachePolicy="memory-disk"
                  recyclingKey={`detail-${item.id ?? ''}-${activeUri}`}
                  onError={onImageError}
                  onLoad={onImageLoad}
                />
              )}
            </View>

            <View style={styles.pillsRow}>
              {slotLabel ? (
                <View style={styles.slotPill}>
                  <ScaledText style={styles.slotPillText}>{slotLabel}</ScaledText>
                </View>
              ) : null}

              {isLocked ? (
                <View style={styles.lockedPill}>
                  <Ionicons name="lock-closed-outline" size={12} color="#173A65" />
                  <ScaledText style={styles.lockedPillText}>
                    {t('outfitMaker.lockedAnchorHint', 'Pinned from your wardrobe')}
                  </ScaledText>
                </View>
              ) : null}

              {item.isWardrobe && !isLocked ? (
                <View style={styles.closetPill}>
                  <Ionicons name="shirt-outline" size={12} color="#475569" />
                  <ScaledText style={styles.closetPillText}>
                    {t('outfitMaker.inCloset', 'In closet')}
                  </ScaledText>
                </View>
              ) : null}
            </View>

            <View style={styles.titleBlock}>
              {cleanBrand ? (
                <ScaledText style={styles.brand}>{cleanBrand.toUpperCase()}</ScaledText>
              ) : null}
              <ScaledText style={styles.itemName}>{cleanName}</ScaledText>
            </View>

            {hasVerifiedPrice ? (
              <View style={styles.priceCard}>
                <ScaledText style={styles.priceCaption}>
                  {t('outfitMaker.originalListingPrice', 'Store listing price')}
                </ScaledText>
                <ScaledText style={styles.priceValue}>
                  {formatMoney(resolvedPrice, resolvedCurrency)}
                </ScaledText>
                {convertedUzs && displayRates?.asOf ? (
                  <ScaledText style={styles.approxLocalPrice}>
                    {t('outfitMaker.approxLocalPrice', {
                      defaultValue: 'Approx. {{amount}} (CBU {{date}})',
                      amount: convertedUzs,
                      date: displayRates.asOf,
                    })}
                  </ScaledText>
                ) : null}
              </View>
            ) : null}

            {merchantHost || offerCaveat ? (
              <View style={styles.metaList}>
                {merchantHost ? (
                  <View style={styles.metaRow}>
                    <Ionicons name="storefront-outline" size={15} color="#58734E" />
                    <ScaledText style={styles.merchantHost}>{merchantHost}</ScaledText>
                  </View>
                ) : null}
                {offerCaveat ? (
                  <View style={styles.metaRow}>
                    <Ionicons name="information-circle-outline" size={15} color="#64748B" />
                    <ScaledText style={styles.caveatText}>{offerCaveat}</ScaledText>
                  </View>
                ) : null}
              </View>
            ) : null}

            <View style={styles.actions}>
              {canOpenBuyUrl ? (
                <TouchableOpacity
                  style={styles.primaryButton}
                  onPress={handleBuyPress}
                  activeOpacity={0.85}
                  accessibilityRole="link"
                  accessibilityLabel={buyLabel}
                >
                  <Ionicons name="bag-handle-outline" size={17} color="#FFFFFF" />
                  <ScaledText style={styles.primaryButtonText}>{buyLabel}</ScaledText>
                </TouchableOpacity>
              ) : null}

              {canSwap && onSwap ? (
                <TouchableOpacity
                  style={[
                    styles.secondaryButton,
                    isSwapping ? styles.secondaryButtonDisabled : null,
                  ]}
                  onPress={handleSwapPress}
                  disabled={Boolean(isSwapping)}
                  activeOpacity={0.8}
                  accessibilityRole="button"
                  accessibilityLabel={t('outfitMaker.swapThisPiece', 'Swap this piece')}
                  accessibilityState={{ busy: Boolean(isSwapping), disabled: Boolean(isSwapping) }}
                >
                  <Ionicons
                    name={isSwapping ? 'sync-outline' : 'swap-horizontal-outline'}
                    size={16}
                    color="#0A1931"
                  />
                  <ScaledText style={styles.secondaryButtonText}>
                    {t('outfitMaker.swapThisPiece', 'Swap this piece')}
                  </ScaledText>
                </TouchableOpacity>
              ) : null}
            </View>
          </ScrollView>
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  overlay: {
    flex: 1,
    justifyContent: 'flex-end',
    backgroundColor: 'rgba(10, 25, 49, 0.45)',
  },
  sheet: {
    maxHeight: '88%',
    backgroundColor: '#FFFFFF',
    borderTopLeftRadius: 26,
    borderTopRightRadius: 26,
    paddingHorizontal: 20,
    paddingTop: 10,
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: -8 },
    shadowOpacity: 0.16,
    shadowRadius: 24,
    elevation: 12,
  },
  handle: {
    alignSelf: 'center',
    width: 44,
    height: 5,
    borderRadius: 3,
    backgroundColor: '#E2E8F0',
    marginBottom: 10,
  },
  headerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 12,
  },
  headerTitle: {
    fontSize: 16,
    fontWeight: '700',
    color: '#0A1931',
  },
  closeButton: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: '#F1F5FA',
    alignItems: 'center',
    justifyContent: 'center',
  },
  scroll: {
    flexGrow: 0,
  },
  scrollContent: {
    gap: 14,
    paddingBottom: 4,
  },
  photoFrame: {
    width: '100%',
    aspectRatio: 1.05,
    borderRadius: 18,
    backgroundColor: '#F5F4F0',
    overflow: 'hidden',
    padding: 12,
  },
  photo: {
    width: '100%',
    height: '100%',
    borderRadius: 12,
  },
  pillsRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  slotPill: {
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 999,
    backgroundColor: '#F1F5F9',
  },
  slotPillText: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.4,
    color: '#334155',
    textTransform: 'uppercase',
  },
  lockedPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 999,
    backgroundColor: '#EBF2FC',
  },
  lockedPillText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#173A65',
  },
  closetPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 999,
    backgroundColor: '#F4F6F9',
  },
  closetPillText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#475569',
  },
  titleBlock: {
    gap: 4,
  },
  brand: {
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 1.1,
    color: '#58734E',
  },
  itemName: {
    fontSize: 18,
    fontWeight: '700',
    lineHeight: 24,
    color: '#0A1931',
  },
  priceCard: {
    backgroundColor: '#F7F9FC',
    borderRadius: 14,
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.06)',
    paddingHorizontal: 14,
    paddingVertical: 12,
    gap: 3,
  },
  priceCaption: {
    fontSize: 11,
    fontWeight: '600',
    color: '#64748B',
  },
  priceValue: {
    fontSize: 21,
    fontWeight: '800',
    color: '#0A1931',
  },
  approxLocalPrice: {
    fontSize: 12,
    fontWeight: '500',
    color: '#475568',
    marginTop: 2,
  },
  metaList: {
    gap: 8,
  },
  metaRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
  },
  merchantHost: {
    fontSize: 13,
    fontWeight: '600',
    color: '#58734E',
    flexShrink: 1,
  },
  caveatText: {
    fontSize: 12,
    color: '#64748B',
    flex: 1,
    lineHeight: 17,
  },
  actions: {
    gap: 10,
    marginTop: 2,
  },
  primaryButton: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    backgroundColor: '#173A65',
    paddingVertical: 14,
    paddingHorizontal: 18,
    borderRadius: 999,
  },
  primaryButtonText: {
    fontSize: 15,
    fontWeight: '700',
    color: '#FFFFFF',
  },
  secondaryButton: {
    width: '100%',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    backgroundColor: '#F1F5FA',
    paddingVertical: 13,
    paddingHorizontal: 18,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.08)',
  },
  secondaryButtonDisabled: {
    opacity: 0.55,
  },
  secondaryButtonText: {
    fontSize: 14,
    fontWeight: '700',
    color: '#0A1931',
  },
});

export default OutfitItemDetailModal;
