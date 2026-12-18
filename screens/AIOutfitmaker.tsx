import {validateOutfitGenerationRequest,OutfitRequestError} from '../src/domain/outfitGenerationRequest';
import {outfitDescription,outfitConceptDisplayTitle,distinctStylingTips,resolveOutfitSelectionSource,shopCardActionMode,shopCardHasDirectListing} from '../src/services/stylingCopy';
import { submitStylistLookFeedback, canRecordLookFeedback, type FeedbackTargetSlot } from '../src/services/stylistFeedback';
import { prepareStylistResponse } from '../features/outfit-generator/utils/stylistResponse';
import {StylistRuntimeDiagnostic} from '../src/components/StylistRuntimeDiagnostic';
import {STYLIST6_DEV_ENABLED, STYLIST6_CLOUD_ENABLED, STYLIST6_DEFAULT_VISUAL_ENABLED, defaultStylist6DevEngine, extractStylist6EditorialFields, invokeStylist6Bridge, invokeStylist6Cloud, recoverStylist6CloudResult, buildStylist6BridgeBody, acceptStylist6DevDeck, acceptStylist6CloudDeck, applyStylist6CloudBudgetFx, isStylist6CloudVersion, isStylist6DevVersion, stylist6CloudCompletion, stylist6Language, stylist6VisualDiagnostic, stylist6CloudRecentExclusions, stylist6CloudRecentImageUrls, stylist6CloudRecentProductNames, requestStylist6SlotSwap, normalizeStylist6Preferences, deriveStylist6Presentation, summarizeOwnedWardrobeForStylist6, type DevEngine, type Stylist6SwapSlot, type Stylist6CloudRequest} from '../src/services/stylist6Dev';
import {loadStylistCatalogInventory} from '../src/services/stylistCatalogInventory';
import {displayedRotation} from '../src/domain/outfitRotation';
import {outfitCoherence} from '../src/domain/outfitCoherence';
import {recentLookSimilarity} from '../src/domain/outfitVisualSignature';
import {stylingCopyParts} from '../src/services/stylingCopy';
import {stylingContext, type StylingBodyProfile, type StylingAppearanceProfile} from '../src/domain/stylingContext';
import { stylistCalendarItems } from '../features/calendar/outfitSlots';
import {formatUzsPrice} from '../src/utils/uzsPrice';
import { useUzsDisplayRates } from '../hooks/useUzsPrice';
import { resolveStylistWeather } from '../src/domain/outfitComposition';
import { getBudgetRates } from '../src/services/budgetRates';
import { budgetFxContext, fitsBudgetAmount, type BudgetFxSnapshot } from '../src/domain/budgetFx';
import { parseBudgetControl, strictestOutfitBudget } from '../src/domain/outfitBudgetSelection';
import readinessLogger from '../src/utils/logger';
import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { View, TouchableOpacity, ScrollView, Dimensions, StyleSheet, Platform, Modal, TextInput, Alert, Linking, KeyboardAvoidingView, Pressable } from 'react-native';
import { ScaledText } from '../components/ui/ScaledText';
import { SafeAreaView, useSafeAreaInsets } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import { Ionicons } from '@expo/vector-icons';
import { useNavigation, useRoute } from '@react-navigation/native';
import * as Haptics from "expo-haptics";
import { LinearGradient } from 'expo-linear-gradient';

import { BlurView } from 'expo-blur';
import Reanimated, { FadeIn, FadeInUp, FadeOut, FadeOutUp, useReducedMotion } from 'react-native-reanimated';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../lib/supabase';
import { withRequestDeadline } from '../src/lib/requestDeadline';
import { RequestTimeoutError } from '../src/lib/requestDeadline';
import { OutfitGenerationFailure, outfitGenerationFailure } from '../src/services/outfitGenerationFailure';
import { useShopCatalog } from '../hooks/useShopCatalog';
import { recordShownOutfits, rotationScope, generationRequestId, getRotationHistory, recordDisplayedDeck } from '../src/services/recentOutfitIds';
import { collapseSimilarByName, isTrustedProductImage, isBrandCatalogImage, preferMappedMacro, hasUsableProductName, inferCatalogColor, inferShopRowMacro } from '../src/utils/shopCatalogOrder';
import { passesStyleJudge, humanizeProductName, SHORT_SLEEVE_RE, STRIP_SHORT_SLEEVE_RE } from '../features/outfit-generator/utils/occasionRules';
import LiquidGlass2026Theme, { SpatialElevation } from '../constants/LiquidGlass2026Theme';
import * as Location from 'expo-location';
import Config from '../src/config/env';
import { saveCloudOutfit } from '../src/services/savedOutfitService';
import { confirmedImageReplacements, replaceGeneratedOutfitImages, replaceSavedOutfitImages } from '../src/utils/confirmedOutfitMedia';
import { localDateKey, parseCalendarDate, shiftCalendarDay } from '../src/utils/calendarDate';
import { authEvents } from '../store/authEvents';
import { readCalendarLogs, updateCalendarLogs } from '../src/services/calendarStorage';
import { createOutfitLog, resolveCalendarOccasion } from '../features/calendar/types';
import AIThinkingAnimation from '../components/AIThinkingAnimation';
import { extractResolvedOutfitPreviews, resolveMakerScreenPhase } from '../src/utils/thinkingArchitecture';
import { canonicalizeMacroCategory } from '../src/utils/categoryMapper';
import {
    analyzeDeckProductDiversity,
    assembleDiverseDeck,
    canonicalProductKey,
    diversitySlotOf,
    productIdentityKeys,
    productIdentityOf,
    type DiversitySlot,
} from '../features/outfit-generator/utils/outfitDiversity';
import { isShortsBottom, isFormalLayer, fabricFamily, isSameLayerBaseCategory, PLACEHOLDER_PANTS, PLACEHOLDER_SHOES, getBackendMacroCategory, isCompleteNormalizedOutfit, isFourSlotLook, REAL_IMAGE_RE, createSlotNormalizer, ensureSlotFloors } from '../features/outfit-generator/utils/normalizeSlots';
import { parseBudgetFromText, stripBudgetFromText, outfitShopSpend, outfitTotalQuote, formatMoney, budgetCandidatesFromText, budgetInCurrency, resolveShopQuote, withOutfitBudget, mixedCurrencyPriced, outfitCurrencySubtotals, outfitReferencedTotal } from '../src/utils/outfitBudget';
import { getShopDestination } from '../src/utils/shopDestination';
import { parseStylistIntent } from '../features/outfit-generator/utils/stylistIntent';
import { reconcileStylistBriefWithChips } from '../features/outfit-generator/utils/stylistBriefSelection';
import { scoreItemForStyle, normalizeStyleId } from '../features/outfit-generator/utils/styleInference';
import useWardrobeStore from '../store/wardrobeStore';
import { useStylePreferenceStore } from '../store/stylePreferenceStore';
import { useBodyProfileStore, selectActiveProfile } from '../store/bodyProfileStore';
import useAvatarStore from '../store/avatarStore';
import { useTranslation } from 'react-i18next';
import useAuthStore from '../store/auth';
import { SHOP_CATALOG_ITEMS } from '../data/shopCatalogItems';
import { CLASSIC_MENS_ITEMS } from '../data/inspoMensShopItems';
import { useSubscriptionGate } from '../src/hooks/useSubscriptionGate';
import { Image, ExpoImage } from '../src/components/MediaImage';
import { ImageUnavailablePlaceholder, productImageLoadSource, usableProductImageUri, useProductImageRetry } from '../src/components/ProductImageFallback';
import { OutfitItemDetailModal } from '../components/OutfitItemDetailModal';
import { OutfitStylistNotes } from '../components/OutfitStylistNotes';
import {
  buildSwapExcludedIds,
  checkSwappedOutfitBudget,
  filterDislikeFeedbackChips,
  formatLocalizedPlanningDate,
  hasAnyOfferCaveat,
  isSafeHttpUrl,
  localizedSlotLabel,
  outfitComboKey,
  resolveOutfitSwapSourceMode,
} from '../src/utils/outfitResultsLogic';


const { width, height } = Dimensions.get('window');

const SHOP_CATALOG_COUNT_CACHE_TTL_MS = 5 * 60 * 1000;
let cachedActiveShopCatalogCount: { value: number; fetchedAt: number } | null = null;

interface OutfitItem {
  id?: string;
  name: string;
  image: string;
  imageUrl?: string;
  type?: string;
  category?: string;
  macroCategory?: string;
  color?: string;
  brand?: string;
  isWardrobe?: boolean;
  isShopItem?: boolean;
  shopUrl?: string;
  price?: number;
  currency?: string;
  priceFreshness?: string | null;
  offerVerification?: { sizeStockStatus?: string | null; limitations?: string[]; purchaseUrl?: string | null; purchaseUrlValid?: boolean; [key: string]: unknown } | null;
}

interface GeneratedOutfit {
  compositionProtocol?: 'optional-layer-v1';
  explanationVersion?: number;
  concept?: {id:string;title:string;story:string;score?:number};
  /** Catalog-grounded directions, not a cosmetic "three styles" claim. */
  direction?: {id:'signature'|'refresh'|'discovery'|'alternative';qualified:boolean; evidence?:{
    changedSlots?: string[];structuralSlots?:string[];paletteSlots?:string[];distance?:number;
  }};
  /** Only positive matches against actual selected SKU evidence. No raw profile. */
  fashionDiagnostics?: {personalization?: {
    adjustment?: number;
    matchedItems?: number;
    matches?: {type:string;value:string;productId:string}[];
  }};
  selectionSource?: string;
  generationRequestId?:string;
  engineVersion?:string;
  id: string;
  mainImage: string;
  matchScore: number;
  description: string;
  items: OutfitItem[];
  stylingTips?: string;
  /** Structured editorial notes returned by Stylist 6. */
  stylistNote?: string;
  whyItFlattersYou?: string;
  colorStory?: string;
  silhouetteFormula?: string;
  stylingTipsList?: string[];
  /** Previous SKU id after a user-initiated 1-slot swap (for feedback attribution). */
  lastSwappedFromSku?: string | null;
  /** Styling inputs captured at generation time so result copy can be
   * re-localized when the app language changes without a new request. */
  stylingStyle?: string;
  stylingOccasion?: string;
  stylingRequest?: string;
  /** True when tips came from the server and must not be re-derived. */
  serverTips?: boolean;
  weather?: { temp: number; condition: string; city?: string };
}

interface StructuredFeedbackChip {
  id: string;
  labelKey: string;
  defaultLabel: string;
  targetSlot?: FeedbackTargetSlot;
}

const DISLIKE_FEEDBACK_CHIPS: readonly StructuredFeedbackChip[] = [
  { id: 'wrong_shoes', labelKey: 'outfitMaker.feedbackWrongShoes', defaultLabel: 'Wrong shoes', targetSlot: 'shoes' },
  { id: 'wrong_color', labelKey: 'outfitMaker.feedbackWrongColor', defaultLabel: 'Wrong color' },
  { id: 'too_formal', labelKey: 'outfitMaker.feedbackTooFormal', defaultLabel: 'Too formal' },
  { id: 'not_my_fit', labelKey: 'outfitMaker.feedbackNotMyFit', defaultLabel: 'Not my fit' },
  { id: 'over_budget', labelKey: 'outfitMaker.feedbackOverBudget', defaultLabel: 'Over budget' },
];

const LIKE_FEEDBACK_CHIPS: readonly StructuredFeedbackChip[] = [
  { id: 'love_palette', labelKey: 'outfitMaker.feedbackLovePalette', defaultLabel: 'Love palette' },
  { id: 'great_fit', labelKey: 'outfitMaker.feedbackGreatFit', defaultLabel: 'Great fit' },
];

// ── Static catalog fallback, normalized ONCE ────────────────────────────
// candidatePool re-ran toMacro regexes over ~2k bundled items on every
// wardrobe change. Static data never changes — normalize once at module
// scope and reuse. Each entry carries its macro + precomputed image flag.
// Stylist rule-set version — printed on every Generate tap log so a pasted
// log proves exactly which vetoes/picks were live in that build.
export const STYLIST_RULES_VERSION = 'stylist-quality-v1';

// NOTE FOR AI AGENTS: The 1-slot clothing swap ("change clothing") feature is
// intentionally hidden from the UI and not currently being used. Keep all swap
// handlers, undo state, and SlotCell/modal swap controls intact so it can be
// re-enabled cleanly by flipping this flag to `true`.
const ENABLE_LOOK_ITEM_SWAP_UI = false;
interface StaticPoolItem {
  id: string;
  name: string;
  image: string;
  imageUrl: string;
  type: string;
  macroCategory: string;
  color: string;
  brand: string;
  isWardrobe: boolean;
  isShopItem: boolean;
  shopUrl?: string;
  price?: number;
  currency?: string;
  _hasImage: boolean;
}
let staticPoolCache: StaticPoolItem[] | null = null;
// Slot mapping for every shop_catalog row. See inferShopRowMacro.
function shopRowMacro(garmentType: string, name: string, desc: string): string {
  return inferShopRowMacro(garmentType, name, desc);
}

function mapShopCatalogRow(item: {
  id: string;
  name?: string;
  brand?: string;
  description?: string;
  imageUrl?: string;
  garmentType?: string;
  sourceUrl?: string;
  price?: number;
  currency?: string;
  priceFreshness?: string | null;
  offerVerification?: { sizeStockStatus?: string | null; limitations?: string[]; [key: string]: unknown } | null;
}): {
  id: string;
  image: string;
  imageUrl: string;
  type: string;
  category: string;
  macroCategory: string;
  name: string;
  brand: string;
  description: string;
  shopUrl?: string;
  isShopItem: boolean;
  price?: number;
  currency?: string;
  color?: string;
} {
  const macroCategory = shopRowMacro(item.garmentType || '', item.name || '', item.description || '');
  // Humanize feed captions once here ("Front view of a ... - Image 0" never
  // reaches cards or the edge prompt). Keywords survive (only boilerplate is
  // stripped), so scoring is unaffected.
  const displayName = humanizeProductName(item.name) || item.name || 'Clothing Piece';
  return {
    id: item.id,
    image: item.imageUrl || '',
    imageUrl: item.imageUrl || '',
    // 'other' (accessories) keeps non-clothing type/category so downstream
    // keyword fallbacks can never re-derive it as shoes/tops.
    type: macroCategory === 'other' ? 'accessories' : macroCategory === 'outerwear' ? 'outerwear' : item.garmentType === 'upper_body' ? 'tops' : item.garmentType === 'lower_body' ? 'bottoms' : 'shoes',
    category: macroCategory === 'other' ? 'accessories' : macroCategory === 'outerwear' ? 'outerwear' : item.garmentType === 'upper_body' ? 'tops' : item.garmentType === 'lower_body' ? 'bottoms' : 'shoes',
    macroCategory,
    name: displayName,
    brand: item.brand || '',
    description: item.description || (item.name ? `${item.name} by ${item.brand || ''}` : ''),
    shopUrl: item.sourceUrl,
    isShopItem: true,
    // Infer from name/description (the table has no color column) so
    // color-aware rules don't judge blind. Mirrors edge inferShopColor.
    color: inferCatalogColor(item.name, item.description),
    price: typeof item.price === 'number' ? item.price : undefined,
    currency: item.currency,
  };
}

function getStaticPoolItems(): StaticPoolItem[] {
  if (staticPoolCache) return staticPoolCache;
  const out: StaticPoolItem[] = [];
  for (const s of [...(SHOP_CATALOG_ITEMS as any[]), ...(CLASSIC_MENS_ITEMS as any[])]) {
    const id = String((s as any)?.id || '');
    if (!id) continue;
    const macro = shopRowMacro((s as any).garmentType, (s as any).name || '', (s as any).description || '');
    const imageUrl = (s as any).imageUrl || '';
    out.push({
      id,
      name: (s as any).name || 'Shop item',
      image: imageUrl,
      imageUrl,
      type: macro,
      macroCategory: macro,
      color: inferCatalogColor((s as any).name, (s as any).description),
      brand: (s as any).brand || '',
      isWardrobe: false,
      isShopItem: true,
      shopUrl: (s as any).sourceUrl || undefined,
      price: typeof (s as any).price === 'number' ? (s as any).price : undefined,
      currency: (s as any).currency || undefined,
      _hasImage: REAL_IMAGE_RE.test(imageUrl),
    });
  }
  // Collapse same-name ingestions (classic-m shoe-16 vs shoe-17) so one
  // product can't occupy several elite slots.
  staticPoolCache = collapseSimilarByName(out);
  return staticPoolCache;
}

const PLACEHOLDER_SHOES_IMAGE = require('../assets/images/basic_brown_loafers.png');
const PLACEHOLDER_PANTS_IMAGE = require('../assets/images/basic_brown_pants.png');
const PLACEHOLDER_TOP_IMAGE = require('../assets/images/basic_white_tshirt.png');
const PLACEHOLDER_LAYER_IMAGE = require('../assets/images/basic_zip_hoodie.png');

const getSlotImageSource = (item?: OutfitItem): { uri: string } => {
  const raw = item?.imageUrl || (typeof item?.image === 'string' ? item.image : '');
  return { uri: /^(https?:|file:|data:|asset:|content:)/i.test(raw || '') ? raw! : '' };
};

const getOfflineMacroCategory = (type: string, category?: string, name?: string) => {
  // Outerwear keywords win over a generic alias. A blazer stored under
  // category "top"/"tops" must still resolve to "outerwear" (main-top/layer),
  // otherwise the anchor gets locked into the wrong (second-top) slot.
  const t = `${type || ''} ${category || ''} ${name || ''}`.toLowerCase();
  if (SHORT_SLEEVE_RE.test(t)) return 'top';
  if (t.match(/\b(jacket|coat|blazer|hoodie|cardigan|sweater|pullover|vest|puffer|outerwear|trench|peacoat|bomber)\b/)) return 'outerwear';

  // Then honor any canonical macroCategory alias present in either string
  // (e.g. shop_catalog's `upper_body` / `lower_body`). Falling back to
  // keyword matching afterwards.
  const aliasHit = canonicalizeMacroCategory(type) !== 'other'
    ? canonicalizeMacroCategory(type)
    : canonicalizeMacroCategory(category || '');
  if (aliasHit !== 'other') return aliasHit;

  if (t.match(/\b(pant|trouser|jeans?|bottom|shorts?|skirt|lower[_\s-]?body)\b/) && !SHORT_SLEEVE_RE.test(t)) return 'bottom';
  if (t.match(/\b(shoe|sneaker|boot|loafer|sandal|footwear|trainer|derby|derbies|moccasin|driver|mule|clog)\b/)) return 'shoes';
  if (t.match(/\b(shirt|t-shirt|tee|blouse|polo|top|dress|upper[_\s-]?body)\b/)) return 'top';
  return 'top';
};

// ── AI styles — aligned 1:1 with Style Quiz personalities ──────────────
// Quiz ids: classic / semi_classic / minimalist / casual / old_money.
// `business_casual` is kept as a legacy alias of `classic` so old saved
// outfits / deep-links keep working.
const aiStyles = [
  { id: 'old_money', label: 'Old Money', icon: 'diamond', desc: 'Classic, refined pieces with a subtle focus on pure luxury.', quizId: 'old_money' },
  { id: 'semi_classic', label: 'Semi-Classic', icon: 'umbrella', desc: 'Refined everyday elegance — tailored touches with relaxed comfort.', quizId: 'semi_classic' },
  { id: 'minimalist', label: 'Minimalist', icon: 'remove', desc: 'Clean lines, neutral colors, and essential wardrobe staples.', quizId: 'minimalist' },
  { id: 'casual', label: 'Casual', icon: 'cafe', desc: 'Relaxed, effortless style with well-fitted basics and clean combos.', quizId: 'casual' },
  { id: 'classic', label: 'Classic', icon: 'briefcase', desc: 'Sharp, tailored looks perfect for the modern workplace.', quizId: 'classic' },
  { id: 'business_casual', label: 'Modern Professional', icon: 'briefcase', desc: 'Sharp, tailored looks perfect for the modern workplace.', quizId: 'classic' },
];

/** Human-readable style name for user-facing copy ("old_money" -> "Old Money"). */
function styleLabelFor(styleId: string): string {
  const known = aiStyles.find((s) => s.id === styleId)?.label;
  if (known) return known;
  return String(styleId || 'casual')
    .split('_')
    .map((w) => (w ? w.charAt(0).toUpperCase() + w.slice(1) : w))
    .join(' ');
}

/** "An Old Money" / "A Casual" — description lead-in with correct article. */

function mapQuizStyleToAiStyle(quizId?: string | null): string {
  if (!quizId) return 'old_money';
  const key = String(quizId).toLowerCase().replace(/[\s-]+/g, '_');
  if (key === 'semi-classic' || key === 'semi_classic') return 'semi_classic';
  if (key === 'old_money' || key === 'oldmoney') return 'old_money';
  if (key === 'minimalist') return 'minimalist';
  if (key === 'casual') return 'casual';
  if (key === 'classic' || key === 'business_casual') return 'classic';
  return 'old_money';
}

// ── Occasion presets for the "Where are you going?" step ───────────────
// ids match COLLECTION_CATEGORIES / calendar occasions.
const OCCASION_PRESETS = [
  { id: 'work', label: 'Work', icon: 'briefcase-outline', emoji: '💼' },
  { id: 'casual', label: 'Casual', icon: 'cafe-outline', emoji: '☕' },
  { id: 'date', label: 'Date night', icon: 'heart-outline', emoji: '💕' },
  { id: 'formal', label: 'Formal', icon: 'diamond-outline', emoji: '🤵' },
  { id: 'sport', label: 'Sport', icon: 'fitness-outline', emoji: '🏃' },
  { id: 'travel', label: 'Travel', icon: 'airplane-outline', emoji: '✈️' },
] as const;

function useDesignTokens() {
  const isDark = false;
  return {
    isDark,
    bg: LiquidGlass2026Theme.colors.background.primary,
    glass: 'rgba(255, 255, 255, 0.56)',
    glassStrong: 'rgba(255, 255, 255, 0.76)',
    heroGradient: ['#F2F7FC', '#ECF3FA', '#FAFCFF'] as readonly [string, string, string],
    panelHighlight: ['#FFFFFF', '#F6F8FA'] as readonly [string, string],
    textPrimary: LiquidGlass2026Theme.colors.text.primary,
    textSecondary: LiquidGlass2026Theme.colors.text.secondary,
    accent: '#2B5CE9',
    success: '#10B981',
    borderGlass: 'rgba(255, 255, 255, 0.5)',
  };
}

type TranslateFn = (key: string, opts?: any) => string;
const getAiStyleLabel = (id: string, t: TranslateFn) => {
  const style = aiStyles.find(s => s.id === id);
  return t(`outfitMaker.style_${id}`, { defaultValue: style?.label || id });
};

const getAiStyleDesc = (id: string, t: TranslateFn) => {
  const style = aiStyles.find(s => s.id === id);
  return t(`outfitMaker.styleDesc_${id}`, { defaultValue: style?.desc || '' });
};

/** Localized occasion preset name. `date` renders as "Date night" via dateNight. */
const getOccasionLabel = (id: string, t: TranslateFn) => {
  const preset = OCCASION_PRESETS.find(o => o.id === id);
  const key = id === 'date' ? 'dateNight' : id;
  return t(`outfitMaker.${key}`, { defaultValue: preset?.label || id });
};

/** Show a complete, currency-honest outfit total. A reference FX quote
 * is explicitly approximate; the underlying shop cards keep merchant units.
 * Unknown prices and stale or absent FX never result in guessed totals. */
function outfitTotalDisplay(items: any[], catalog: any[] | undefined, rates: BudgetFxSnapshot | null,
  budget?: ReturnType<typeof parseBudgetFromText>): { label: string; converted: boolean; referenceDate?: string } | null {
  const total = outfitTotalQuote(items as any[], catalog as any[]);
  const fx = rates || budget?.fx?.snapshot || null;
  if (!total?.currency) {
    // Mixed USD / UZS / EUR / GBP now totals in local currency whenever
    // a validated CBU reference is available. Never add unlike units.
    const referenced = outfitReferencedTotal(items as any[], catalog as any[], fx);
    if (referenced) return {
      label: `≈${formatMoney(referenced.price, 'UZS')}`, converted: true, referenceDate: referenced.asOf,
    };
    if (!budget) return null;
    const spend = outfitShopSpend(items as any[], catalog as any[], budget.currency, budget.fx);
    return Number.isFinite(spend) ? {
      label: `${formatMoney(spend, budget.currency)} / ${formatMoney(budget.amount, budget.currency)}`,
      converted: !!budget.fx, referenceDate: budget.fx?.snapshot.asOf,
    } : null;
  }
  if (total.currency !== 'UZS') {
    const converted = formatUzsPrice(total.price, total.currency, fx);
    if (converted) return {label: `≈${converted}`, converted: true, referenceDate: fx?.asOf};
  }
  const label = formatMoney(total.price, total.currency);
  return label ? { label, converted: false } : null;
}

/** Payload describing a tapped slot tile for the item-detail modal. */
interface SlotInspectPayload {
  item: OutfitItem;
  slotLabel: string;
  macro: string;
  price?: number;
  priceCurrency?: string;
  buyUrl: string;
  showBuyButton: boolean;
  buyLabel: string;
  isLocked: boolean;
  canSwap: boolean;
  swapSlot: Stylist6SwapSlot | null;
}

interface OutfitSlotGridProps {
  items: OutfitItem[];
  weather?: { temp: number; condition: string };
  /** Shop catalog rows (with price/currency) so tiles can show listed prices. */
  priceCatalog?: any[];
  /** New-clothing results must give every displayed item a purchase action. */
  showBuyButtons?: boolean;
  /** Enable 1-tap surgical slot replacement (Stylist 6 looks only). */
  canSwapItems?: boolean;
  /** Locked user anchor item ID cannot be swapped away. */
  lockedItemId?: string;
  /** Active slot currently being swapped (e.g. 'shoes') for inline loading state. */
  swappingSlot?: string | null;
  /** Invoked when the user taps Swap on an unlocked Stylist 6 tile. */
  onSwapSlot?: (slot: Stylist6SwapSlot, item: OutfitItem) => void;
  /** Invoked when the user taps a tile body to inspect the piece. */
  onInspectItem?: (payload: SlotInspectPayload) => void;
}

// Memoized slot cell with expo-image memory-disk caching. Previously each
// cell used RN <Image> (re-decoded on every slotConfig change) with an
// inline onPress closure — re-rendering + re-decoding all 4 tiles whenever
// any slot changed (flicker + dropped frames during generation streaming).
const SlotCell = React.memo(function SlotCell({
  slotKey,
  label,
  brand,
  name,
  price,
  priceCurrency,
  imageSource,
  imageUri,
  itemId,
  buyUrl,
  showBuyButton,
  buyLabel,
  photoUnavailableLabel,
  textSecondary,
  textPrimary,
  onBuy,
  canSwap,
  isSwapping,
  swapLabel,
  swappingLabel,
  onSwap,
  isWardrobe,
  isLocked,
  inClosetLabel,
  onInspect,
}: {
  slotKey: string;
  label: string;
  brand?: string;
  name: string;
  price?: number;
  priceCurrency?: string;
  imageSource: number | { uri: string };
  imageUri?: string;
  itemId?: string;
  buyUrl: string;
  showBuyButton: boolean;
  buyLabel: string;
  photoUnavailableLabel: string;
  textSecondary: string;
  textPrimary: string;
  onBuy: (url: string) => void;
  canSwap?: boolean;
  isSwapping?: boolean;
  swapLabel?: string;
  swappingLabel?: string;
  onSwap?: () => void;
  isWardrobe?: boolean;
  isLocked?: boolean;
  inClosetLabel?: string;
  onInspect?: () => void;
}) {
  // Cards always show the original listing price and currency. Never convert
  // per-card prices: a converted guess would mislabel the listing, and
  // mixed-currency outfits have no valid combined total.
  const displayPrice = typeof price === 'number' && price > 0 && priceCurrency
    ? formatMoney(price, priceCurrency)
    : null;
  const cleanBrand = typeof brand === 'string' ? brand.trim() : '';
  const trimmedName = typeof name === 'string' ? name.trim() : '';
  const displayName =
    trimmedName.length > 4 &&
    trimmedName === trimmedName.toUpperCase() &&
    /[A-Z]/.test(trimmedName)
      ? trimmedName
          .toLowerCase()
          .replace(/(^|[\s-/])([a-z])/g, (_, sep: string, ch: string) => `${sep}${ch.toUpperCase()}`)
      : trimmedName;
  const handleBuy = React.useCallback(() => onBuy(buyUrl), [onBuy, buyUrl]);
  const handleSwap = React.useCallback(() => {
    if (onSwap && !isSwapping) onSwap();
  }, [onSwap, isSwapping]);
  // Image honesty: a missing URL or a failed load becomes an explicit
  // labeled 'photo unavailable' tile — never a silent grey box posing as the
  // product photo. One bounded cache-busting retry absorbs CDN hiccups.
  const bundledSource = typeof imageSource === 'number' ? imageSource : null;
  const { phase, activeUri, onImageError, onImageLoad } = useProductImageRetry(
    bundledSource === null ? imageUri : null, 10000);
  const imageUnavailable = bundledSource === null && (phase === 'unavailable' || !activeUri);
  const showClosetPill = Boolean(isWardrobe && inClosetLabel && !displayPrice);
  return (
    <View key={slotKey} style={slotStyles.cell}>
      <TouchableOpacity
        testID={`slot-inspect-${slotKey}`}
        style={slotStyles.cardBody}
        activeOpacity={onInspect ? 0.9 : 1}
        disabled={!onInspect}
        onPress={onInspect}
        accessibilityRole={onInspect ? 'button' : undefined}
        accessibilityLabel={`${label}: ${displayName}`}
      >
        <View style={slotStyles.imageFrame}>
          {imageUnavailable ? (
            <ImageUnavailablePlaceholder
              testID={`slot-photo-unavailable-${slotKey}`}
              label={photoUnavailableLabel}
              style={slotStyles.image}
            />
          ) : (
            <ExpoImage
              source={bundledSource ?? productImageLoadSource(activeUri)}
              placeholderContentFit="contain"
              style={slotStyles.image}
              contentFit="contain"
              cachePolicy="memory-disk"
              recyclingKey={`${slotKey}-${itemId ?? ''}-${activeUri}`}
              onError={bundledSource === null ? onImageError : undefined}
              onLoad={bundledSource === null ? onImageLoad : undefined}
            />
          )}
          {isSwapping ? <View pointerEvents="none" style={slotStyles.swappingOverlay} /> : null}
          {isLocked ? (
            <View pointerEvents="none" style={slotStyles.lockBadge}>
              <Ionicons name="lock-closed" size={10} color="#102A40" />
            </View>
          ) : null}
        </View>
        <View style={slotStyles.specDock}>
          <View style={slotStyles.specTextCol}>
            <ScaledText style={slotStyles.brandTitle} numberOfLines={1} minScale={0.78}>
              {cleanBrand || displayName}
            </ScaledText>
            {displayPrice ? (
              <ScaledText style={slotStyles.price} numberOfLines={1} minScale={0.65}>
                {displayPrice}
              </ScaledText>
            ) : showClosetPill ? (
              <View style={slotStyles.closetPill}>
                <Ionicons name="shirt-outline" size={11} color="#122F45" />
                <ScaledText style={slotStyles.closetPillText} numberOfLines={1} minScale={0.82}>{inClosetLabel}</ScaledText>
              </View>
            ) : null}
          </View>
          {showBuyButton ? (
            <TouchableOpacity
              style={slotStyles.storeIconBtn}
              onPress={handleBuy}
              activeOpacity={0.82}
              hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
              accessibilityRole="link"
              accessibilityLabel={`${buyLabel} ${displayName}`}
            >
              <Ionicons name="bag-handle-outline" size={13} color="#FFFFFF" />
            </TouchableOpacity>
          ) : null}
        </View>
      </TouchableOpacity>
      {/* NOTE FOR AI AGENTS: Swap UI is currently hidden via ENABLE_LOOK_ITEM_SWAP_UI = false (not currently used). Keep code intact. */}
      {canSwap && onSwap ? (
        <TouchableOpacity
          testID={`slot-swap-${slotKey}`}
          style={[slotStyles.swapBadge, isSwapping ? slotStyles.swapBadgeBusy : null]}
          onPress={handleSwap}
          disabled={Boolean(isSwapping)}
          activeOpacity={0.75}
          hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
          accessibilityRole="button"
          accessibilityLabel={isSwapping ? (swappingLabel || 'Swapping…') : `${swapLabel || 'Swap'} ${label}`}
          accessibilityState={{ busy: Boolean(isSwapping), disabled: Boolean(isSwapping) }}
        >
          <Ionicons name={isSwapping ? 'sync-outline' : 'swap-horizontal-outline'} size={15} color={isSwapping ? '#2B5CE9' : '#102A40'} />
        </TouchableOpacity>
      ) : null}
    </View>
  );
});

function OutfitSlotGrid({
  items,
  weather,
  priceCatalog,
  showBuyButtons = false,
  canSwapItems = false,
  lockedItemId,
  swappingSlot = null,
  onSwapSlot,
  onInspectItem,
}: OutfitSlotGridProps) {
  const D = useDesignTokens();
  const { t } = useTranslation();

  // Render the validated snapshot verbatim. Never replace shorts, recolor
  // garments, or add a stock product while rendering a result. Cards are
  // ordered head-to-toe so the 2x2 grid reads top → layer → bottom → shoes.
  const slotConfig = React.useMemo(() => {
    const rank: Record<string, number> = { top: 0, outerwear: 1, dress: 1, bottom: 2, shoes: 3, accessory: 4 };
    return items.map((item, idx) => {
      const rawMacro = String(item.macroCategory || item.type || '').trim().toLowerCase();
      const macro = rawMacro === 'accessory' || rawMacro === 'dress'
        ? rawMacro
        : canonicalizeMacroCategory(item.macroCategory || item.type || '');
      const labels: Record<string, string> = {
        top: t('calendar.top'),
        outerwear: t('calendar.layer'),
        bottom: t('calendar.bottom'),
        shoes: t('calendar.shoes'),
        accessory: t('outfitMaker.slotAccessory', 'Accessory'),
        dress: t('outfitMaker.slotDress', 'Dress'),
      };
      const keys: Record<string, string> = { top: 'second-top', outerwear: 'main-top', bottom: 'pants', shoes: 'shoes', accessory: 'accessory', dress: 'dress' };
      return { idx, key: `${keys[macro] || macro}-${item.id}`, macro, label: labels[macro] || t('common.item'), item };
    }).sort((a, b) => ((rank[a.macro] ?? 5) - (rank[b.macro] ?? 5)) || (a.idx - b.idx));
  }, [items, t]);

  const handleBuy = useCallback(async (url: string) => {
    if (!/^https?:\/\//i.test(String(url || ''))) {
      Alert.alert(
        t('outfitMaker.storeOpenErrorTitle', 'Could not open store'),
        t('outfitMaker.storeOpenErrorMessage', 'Please try again or open the product in your browser.'),
      );
      return;
    }
    try {
      await Linking.openURL(url);
    } catch (error) {
      console.warn('[stylist-buy] Could not open destination', error);
      Alert.alert(
        t('outfitMaker.storeOpenErrorTitle', 'Could not open store'),
        t('outfitMaker.storeOpenErrorMessage', 'Please try again or open the product in your browser.'),
      );
    }
  }, [t]);

  const buyLabel = t('outfitMaker.buy', 'Buy');
  const viewStoreLabel = t('outfitMaker.viewProductAtStore', 'Check at store');
  // Compact two-column CTA: the long label truncates ("Проверить в м…").
  const viewStoreShortLabel = t('outfitMaker.viewProductAtStoreShort', 'Check store');
  const photoUnavailableLabel = t('common.photoUnavailable', 'Photo unavailable');
  const swapLabel = t('outfitMaker.swapItem', 'Swap');
  const swappingLabel = t('outfitMaker.swappingItem', 'Swapping…');
  const inClosetLabel = t('outfitMaker.inCloset', 'In closet');
  return (
    <View style={slotStyles.grid}>
      {slotConfig.filter((slot) => !!slot.item?.id && !!slot.item?.name).map((slot) => {
        const src = getSlotImageSource(slot.item);
        const quote = resolveShopQuote(slot.item, priceCatalog);
        const buyUrl = getShopDestination({
          brand: slot.item?.brand,
          name: slot.item?.name,
          shopUrl: slot.item?.shopUrl,
        });
        const isLocked = Boolean(lockedItemId && String(slot.item?.id) === String(lockedItemId));
        const swappableSlot = (['top', 'outerwear', 'bottom', 'shoes', 'accessory', 'dress'].includes(slot.macro)
          ? slot.macro
          : null) as Stylist6SwapSlot | null;
        const allowSwap = Boolean(canSwapItems && onSwapSlot && swappableSlot && !isLocked);
        const isViewStore = shopCardActionMode(slot.item) === 'view_store';
        const showBuy = showBuyButtons && slot.item.isWardrobe !== true && shopCardHasDirectListing(slot.item);
        return (
          <SlotCell
            key={slot.key}
            slotKey={slot.key}
            label={slot.label}
            brand={slot.item?.brand || undefined}
            name={slot.item?.name || ''}
            price={quote?.price}
            priceCurrency={quote?.currency || undefined}
            imageSource={src}
            imageUri={typeof src === 'object' ? src.uri : undefined}
            itemId={slot.item?.id ? String(slot.item.id) : undefined}
            buyUrl={buyUrl}
            showBuyButton={showBuy}
            buyLabel={isViewStore ? viewStoreShortLabel : buyLabel}
            photoUnavailableLabel={photoUnavailableLabel}
            textSecondary={D.textSecondary}
            textPrimary={D.textPrimary}
            onBuy={handleBuy}
            canSwap={allowSwap}
            isSwapping={Boolean(swappableSlot && swappingSlot === swappableSlot)}
            swapLabel={swapLabel}
            swappingLabel={swappingLabel}
            onSwap={allowSwap && swappableSlot && onSwapSlot ? () => onSwapSlot(swappableSlot, slot.item) : undefined}
            isWardrobe={slot.item.isWardrobe === true}
            isLocked={isLocked}
            inClosetLabel={inClosetLabel}
            onInspect={onInspectItem
              ? () => onInspectItem({
                  item: slot.item,
                  slotLabel: slot.label,
                  macro: slot.macro,
                  price: quote?.price,
                  priceCurrency: quote?.currency || undefined,
                  buyUrl,
                  showBuyButton: showBuy,
                  buyLabel: isViewStore ? viewStoreLabel : buyLabel,
                  isLocked,
                  canSwap: allowSwap,
                  swapSlot: swappableSlot,
                })
              : undefined}
          />
        );
      })}
    </View>
  );
}

// Generation and offline fallback share the deterministic domain kernel.

const slotStyles = StyleSheet.create({
  grid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    marginBottom: 14,
    rowGap: 12,
    width: '100%',
  },
  cell: {
    width: '48.2%',
    borderRadius: 24,
    backgroundColor: '#FFFFFF',
    padding: 6,
    borderWidth: 1,
    borderColor: 'rgba(16,42,64,0.08)',
    shadowColor: '#0F2537',
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.06,
    shadowRadius: 16,
    elevation: 3,
  },
  cellFullWidth: {
    width: '100%',
  },
  cardBody: {
    flexGrow: 1,
  },
  imageFrame: {
    width: '100%',
    aspectRatio: 0.88,
    backgroundColor: '#FFFFFF',
    borderRadius: 18,
    padding: 8,
    position: 'relative',
    overflow: 'hidden',
  },
  image: {
    width: '100%',
    height: '100%',
  },
  swappingOverlay: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: 'rgba(255,255,255,0.52)',
  },
  lockBadge: {
    position: 'absolute',
    top: 6,
    left: 6,
    width: 24,
    height: 24,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(255,255,255,0.92)',
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: 'rgba(16,42,64,0.12)',
  },
  specDock: {
    marginTop: 6,
    backgroundColor: '#F4F7FA',
    borderRadius: 15,
    paddingHorizontal: 8,
    paddingVertical: 8,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 5,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: 'rgba(16,42,64,0.06)',
  },
  specTextCol: {
    flex: 1,
    gap: 2,
    justifyContent: 'center',
  },
  brandTitle: {
    fontSize: 9.5,
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 0.45,
    color: '#64748B',
  },
  price: {
    ...LiquidGlass2026Theme.typography.scale.bodySmall,
    fontSize: 12.5,
    fontWeight: '800',
    color: '#102A40',
    letterSpacing: -0.3,
  },
  closetPill: {
    alignSelf: 'flex-start',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 99,
    backgroundColor: '#FFFFFF',
  },
  closetPillText: {
    fontSize: 10.5,
    fontWeight: '700',
    color: '#122F45',
  },
  storeIconBtn: {
    width: 28,
    height: 28,
    borderRadius: 14,
    backgroundColor: '#122F45',
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: '#122F45',
    shadowOffset: { width: 0, height: 3 },
    shadowOpacity: 0.16,
    shadowRadius: 6,
    elevation: 2,
  },
  swapBadge: {
    position: 'absolute',
    top: 8,
    right: 8,
    zIndex: 2,
    width: 30,
    height: 30,
    borderRadius: 15,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(255,255,255,0.92)',
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.10)',
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.08,
    shadowRadius: 4,
    elevation: 2,
  },
  swapBadgeBusy: {
    backgroundColor: '#EEF4FF',
    borderColor: 'rgba(43,92,233,0.35)',
  },
});

const formatPlanningDate = (date: Date): string =>
  date.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' });

const AIOutfitGenerator = () => {
  const navigation = useNavigation<any>();
  const route = useRoute<any>();
  // ── Post-trial soft gate: page stays open, Generate → Paywall ──
  // free.aiOutfits = 0 → consumeOrPaywall denies + navigates to Paywall.
  // Trial-active (effectiveTier premium) and paid users pass through.
  const { requireFeature, consumeOrPaywall } = useSubscriptionGate();
  const [lookRatings, setLookRatings] = useState<Record<string, -1 | 1>>({});
  const [lookFeedbackTags, setLookFeedbackTags] = useState<Record<string, string[]>>({});
  // Per-look pending keys: rating one look must never lock the other cards.
  const [feedbackPendingKeys, setFeedbackPendingKeys] = useState<Record<string, true>>({});
  const feedbackPendingRef = React.useRef<Record<string, true>>({});
  const markFeedbackPending = (key: string, pending: boolean) => {
    const next = { ...feedbackPendingRef.current };
    if (pending) next[key] = true;
    else delete next[key];
    feedbackPendingRef.current = next;
    setFeedbackPendingKeys(next);
  };
  const [swappingSlotKey, setSwappingSlotKey] = useState<string | null>(null);
  const [swapUndoMap, setSwapUndoMap] = useState<Record<string, {
    previousOutfit: GeneratedOutfit;
    swappedSlot: Stylist6SwapSlot;
    previousItemName: string;
  }>>({});
  const [swapExcludedByLook, setSwapExcludedByLook] = useState<Record<string, string[]>>({});
  const [swapErrorByLook, setSwapErrorByLook] = useState<Record<string, string>>({});
  const [swapBudgetWarnByLook, setSwapBudgetWarnByLook] = useState<Record<string, { cap: string }>>({});
  const swapAbortRef = React.useRef<AbortController | null>(null);
  const [expandedNoteIds, setExpandedNoteIds] = useState<Record<string, boolean>>({});
  const [inspectedItem, setInspectedItem] = useState<(SlotInspectPayload & { outfitId: string }) | null>(null);
  // Honest partial-deck explanation, published only with a validated deck.
  const [inventoryNote, setInventoryNote] = useState<string | null>(null);
  const [savingLookKey, setSavingLookKey] = useState<string | null>(null);
  const savingLookRef = React.useRef<string | null>(null);
  const [plannedDateByCombo, setPlannedDateByCombo] = useState<Record<string, string>>({});
  const savedWardrobeOutfits = useWardrobeStore((s) => s.outfits);
  const savedComboKeys = useMemo(() => {
    const keys = new Set<string>();
    for (const saved of savedWardrobeOutfits || []) {
      if (!saved || (saved as any).saved !== true || !Array.isArray((saved as any).itemIds)) continue;
      keys.add(outfitComboKey((saved as any).itemIds.map((id: string) => ({ id }))));
    }
    return keys;
  }, [savedWardrobeOutfits]);
  const [optInAppearanceProfile] = useState<StylingAppearanceProfile | undefined>(undefined);

  const submitLookFeedback = async (look: GeneratedOutfit, rating: -1 | 1) => {
    const key = `${look.generationRequestId}:${look.id}`;
    if (feedbackPendingRef.current[key]) return;
    markFeedbackPending(key, true);
    try {
      const sameDirection = lookRatings[key] === rating;
      const existingTags = sameDirection ? (lookFeedbackTags[key] || []) : [];
      const targetSlot: FeedbackTargetSlot | null = existingTags.includes('wrong_shoes') ? 'shoes' : null;
      await submitStylistLookFeedback(look, rating, {
        targetSlot,
        feedbackTags: existingTags.length ? existingTags : undefined,
        swappedFromSku: look.lastSwappedFromSku ?? undefined,
      });
      setLookRatings((previous) => ({ ...previous, [key]: rating }));
      if (!sameDirection) {
        setLookFeedbackTags((previous) => ({ ...previous, [key]: [] }));
      }
    } catch {
      Alert.alert(t('common.error'), t('outfitMaker.feedbackUnavailable'));
    } finally {
      markFeedbackPending(key, false);
    }
  };

  const toggleLookFeedbackChip = async (
    look: GeneratedOutfit,
    rating: -1 | 1,
    chip: StructuredFeedbackChip,
  ) => {
    const key = `${look.generationRequestId}:${look.id}`;
    if (feedbackPendingRef.current[key]) return;
    const currentTags = lookFeedbackTags[key] || [];
    const nextTags = currentTags.includes(chip.id)
      ? currentTags.filter((tag) => tag !== chip.id)
      : [...currentTags, chip.id];
    const targetSlot: FeedbackTargetSlot | null = nextTags.includes('wrong_shoes')
      ? 'shoes'
      : (chip.targetSlot && nextTags.includes(chip.id) ? chip.targetSlot : null);
    markFeedbackPending(key, true);
    try {
      await submitStylistLookFeedback(look, rating, {
        targetSlot,
        feedbackTags: nextTags,
        swappedFromSku: look.lastSwappedFromSku ?? undefined,
      });
      setLookRatings((previous) => ({ ...previous, [key]: rating }));
      setLookFeedbackTags((previous) => ({ ...previous, [key]: nextTags }));
      void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light).catch(() => undefined);
    } catch {
      Alert.alert(t('common.error'), t('outfitMaker.feedbackUnavailable'));
    } finally {
      markFeedbackPending(key, false);
    }
  };

  const buildStylist6Personalization = (): Pick<
    Stylist6CloudRequest,
    'preferences' | 'presentation' | 'bodyProfile' | 'appearanceProfile' | 'ownedWardrobeSummary' | 'dislikedPatterns'
  > => {
    const rawPrefs = useStylePreferenceStore.getState().preferences;
    const normalizedPrefs = normalizeStylist6Preferences(rawPrefs);
    const dislikedPatterns = Array.isArray(normalizedPrefs?.dislikedPatterns)
      ? (normalizedPrefs.dislikedPatterns as string[])
      : undefined;
    const fitPref = typeof normalizedPrefs?.fitPreference === 'string'
      ? normalizedPrefs.fitPreference
      : undefined;

    const activeBody = selectActiveProfile(useBodyProfileStore.getState());
    const avatar = useAvatarStore.getState();
    const authUser = useAuthStore.getState().user;
    const resolvedGender = activeBody?.gender ?? authUser?.gender ?? avatar?.gender ?? null;
    const presentation = deriveStylist6Presentation(resolvedGender);

    let bodyProfile: StylingBodyProfile | undefined;
    if (activeBody) {
      const numericMeasurements: Record<string, number> = {};
      if (activeBody.measurements && typeof activeBody.measurements === 'object') {
        for (const [zone, entry] of Object.entries(activeBody.measurements)) {
          if (entry && typeof entry.valueCm === 'number' && Number.isFinite(entry.valueCm)) {
            numericMeasurements[zone] = entry.valueCm;
          }
        }
      }
      bodyProfile = {
        gender: resolvedGender,
        heightCm: Number.isFinite(activeBody.height?.valueCm) ? activeBody.height.valueCm : null,
        weightKg: typeof activeBody.weightKg === 'number' && Number.isFinite(activeBody.weightKg)
          ? activeBody.weightKg
          : null,
        bodyType: activeBody.bodyType ?? null,
        ...(Object.keys(numericMeasurements).length > 0 ? { measurements: numericMeasurements } : {}),
        ...(fitPref ? { fitPreference: fitPref } : {}),
      };
    } else if (avatar || resolvedGender || fitPref) {
      const parsedHeight = Number(avatar?.heightCm);
      const parsedWeight = Number(avatar?.weightKg);
      bodyProfile = {
        gender: resolvedGender,
        heightCm: Number.isFinite(parsedHeight) && parsedHeight > 0 ? parsedHeight : null,
        weightKg: Number.isFinite(parsedWeight) && parsedWeight > 0 ? parsedWeight : null,
        bodyType: avatar?.bodyType ?? null,
        ...(fitPref ? { fitPreference: fitPref } : {}),
      };
    }

    const ownedItems = useWardrobeStore.getState().items as unknown as Record<string, unknown>[];
    const ownedWardrobeSummary = summarizeOwnedWardrobeForStylist6(ownedItems);
    const appearanceProfile = optInAppearanceProfile?.consentGranted === true
      ? optInAppearanceProfile
      : undefined;

    return {
      ...(normalizedPrefs ? { preferences: normalizedPrefs } : {}),
      ...(presentation ? { presentation } : {}),
      ...(bodyProfile ? { bodyProfile } : {}),
      ...(appearanceProfile ? { appearanceProfile } : {}),
      ...(ownedWardrobeSummary ? { ownedWardrobeSummary } : {}),
      ...(dislikedPatterns && dislikedPatterns.length > 0 ? { dislikedPatterns } : {}),
    };
  };

  // NOTE FOR AI AGENTS: 1-slot clothing swap is currently hidden via ENABLE_LOOK_ITEM_SWAP_UI = false and not being used. Keep intact for future re-enablement.
  const handleSlotSwap = async (
    outfit: GeneratedOutfit,
    outfitIndex: number,
    targetSlot: Stylist6SwapSlot,
    currentItem: OutfitItem,
  ) => {
    if (swappingSlotKey) return;
    const swapKey = `${outfit.id}:${targetSlot}`;
    swapAbortRef.current?.abort();
    const controller = new AbortController();
    swapAbortRef.current = controller;
    setSwappingSlotKey(swapKey);
    setSwapErrorByLook((prev) => {
      if (!prev[outfit.id]) return prev;
      const next = { ...prev };
      delete next[outfit.id];
      return next;
    });
    setSwapBudgetWarnByLook((prev) => {
      if (!prev[outfit.id]) return prev;
      const next = { ...prev };
      delete next[outfit.id];
      return next;
    });

    try {
      const currentItemId = currentItem.id ? String(currentItem.id) : '';
      // Never re-offer pieces already on this look, previously swapped away,
      // or shown on a sibling look; the pinned anchor stays untouched.
      const excludedIds = buildSwapExcludedIds({
        currentItemId,
        outfitItems: outfit.items,
        siblingOutfits: outfits,
        currentOutfitId: outfit.id,
        priorExcluded: swapExcludedByLook[outfit.id] || [],
        lockedItemId: baseItemId,
      });
      const personalization = buildStylist6Personalization();
      const swapEngine: 'stylist6' | 'stylist6cloud' =
        isStylist6DevVersion(outfit.engineVersion) || (STYLIST6_DEV_ENABLED && devEngine === 'stylist6')
          ? 'stylist6'
          : 'stylist6cloud';
      // Provenance comes from the pieces actually on the look, not the
      // current screen toggle (the user may have flipped the source since).
      const swapSourceMode = resolveOutfitSwapSourceMode(outfit.items, currentSource, baseItemId);
      const swapContext: Partial<Stylist6CloudRequest> = {
        style: outfit.stylingStyle || selectedStyle,
        occasion: selectedOccasion || 'Any',
        brief: outfit.stylingRequest || '',
        weather: outfit.weather?.temp != null
          ? { temp: outfit.weather.temp, condition: outfit.weather.condition || 'clear' }
          : undefined,
        budget: resultBudget ? { amount: resultBudget.amount, currency: resultBudget.currency } : undefined,
        sourceMode: swapSourceMode,
        enableVisual: nvidiaVisual === true,
        language: stylist6Language(i18n.language),
        ...personalization,
      };
      const localWardrobeForSwap = swapEngine === 'stylist6' && swapSourceMode !== 'catalog' && wardrobeItems.length > 0
        ? (wardrobeItems as Record<string, unknown>[])
            .filter((item) => item?.isWardrobe !== false)
            .slice(0, 120)
        : undefined;
      const localCatalogForSwap = swapEngine === 'stylist6' && swapSourceMode !== 'wardrobe' && liveShopMapped.length > 0
        ? (liveShopMapped as unknown as Record<string, unknown>[])
        : undefined;
      const swapped = await requestStylist6SlotSwap({
        outfit: outfit as unknown as Record<string, unknown>,
        targetSlot,
        context: swapContext,
        excludedIds,
        engine: swapEngine,
        signal: controller.signal,
        ...(localWardrobeForSwap ? { wardrobeItems: localWardrobeForSwap } : {}),
        ...(localCatalogForSwap ? { catalogRows: localCatalogForSwap } : {}),
      });
      if (!isMounted.current || controller.signal.aborted) return;

      const updatedRaw = swapped.outfit as Record<string, unknown>;
      const updatedItems = Array.isArray(updatedRaw.items)
        ? (updatedRaw.items as OutfitItem[])
        : outfit.items;
      const updatedEditorial = extractStylist6EditorialFields(updatedRaw);
      const updatedDescription =
        typeof updatedRaw.description === 'string' && updatedRaw.description.trim().length > 0
          ? updatedRaw.description.trim()
          : (updatedEditorial.stylistNote || outfit.description);
      const updatedTipsList = updatedEditorial.stylingTips && updatedEditorial.stylingTips.length > 0
        ? distinctStylingTips(updatedDescription, updatedEditorial.stylingTips)
        : outfit.stylingTipsList;
      const updatedOutfit: GeneratedOutfit = {
        ...outfit,
        ...(updatedRaw as Partial<GeneratedOutfit>),
        id: outfit.id,
        generationRequestId: outfit.generationRequestId,
        engineVersion: swapped.generationVersion || outfit.engineVersion,
        description: updatedDescription,
        stylistNote: updatedEditorial.stylistNote ?? outfit.stylistNote,
        whyItFlattersYou: updatedEditorial.whyItFlattersYou ?? outfit.whyItFlattersYou,
        colorStory: updatedEditorial.colorStory ?? outfit.colorStory,
        silhouetteFormula: updatedEditorial.silhouetteFormula ?? outfit.silhouetteFormula,
        stylingStyle: outfit.stylingStyle,
        stylingOccasion: outfit.stylingOccasion,
        stylingRequest: outfit.stylingRequest,
        weather: outfit.weather,
        items: updatedItems,
        mainImage: updatedItems[0]?.image || updatedItems[0]?.imageUrl || outfit.mainImage,
        stylingTipsList: updatedTipsList,
        stylingTips: Array.isArray(updatedTipsList) && updatedTipsList.length > 0
          ? updatedTipsList.join(' ')
          : outfit.stylingTips,
        lastSwappedFromSku: swapped.previousItemId,
      };

      // Honest budget check on the swapped look (real FX only, never guessed).
      const budgetCheck = checkSwappedOutfitBudget({
        items: updatedItems,
        catalog: liveShopMapped,
        budget: resultBudget,
        displayRates,
      });

      setSwapUndoMap((prev) => ({
        ...prev,
        [outfit.id]: {
          previousOutfit: outfit,
          swappedSlot: targetSlot,
          previousItemName: currentItem.name || targetSlot,
        },
      }));
      if (swapped.previousItemId) {
        setSwapExcludedByLook((prev) => ({
          ...prev,
          [outfit.id]: [...new Set([...(prev[outfit.id] || []), swapped.previousItemId as string])],
        }));
      }
      if (budgetCheck.overBudget) {
        setSwapBudgetWarnByLook((prev) => ({
          ...prev,
          [outfit.id]: { cap: budgetCheck.capLabel || '' },
        }));
      }
      setOutfits((current) => current.map((look) => (
        look.id === outfit.id && look.generationRequestId === outfit.generationRequestId
          ? updatedOutfit
          : look
      )));
      void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success).catch(() => undefined);
    } catch {
      if (isMounted.current && !controller.signal.aborted) {
        setSwapErrorByLook((prev) => ({
          ...prev,
          [outfit.id]: t('outfitMaker.swapFailed', {
            defaultValue: 'Could not find a verified replacement for this piece right now.',
          }),
        }));
      }
    } finally {
      if (swapAbortRef.current === controller) swapAbortRef.current = null;
      if (isMounted.current) setSwappingSlotKey((current) => (current === swapKey ? null : current));
    }
  };

  const handleUndoSlotSwap = (outfitId: string) => {
    const undo = swapUndoMap[outfitId];
    if (!undo) return;
    setOutfits((current) => current.map((look) => (
      look.id === outfitId && look.generationRequestId === undo.previousOutfit.generationRequestId
        ? undo.previousOutfit
        : look
    )));
    setSwapUndoMap((prev) => {
      const next = { ...prev };
      delete next[outfitId];
      return next;
    });
    for (const setter of [setSwapErrorByLook, setSwapBudgetWarnByLook] as const) {
      (setter as React.Dispatch<React.SetStateAction<Record<string, any>>>)((prev) => {
        if (!prev[outfitId]) return prev;
        const next = { ...prev };
        delete next[outfitId];
        return next;
      });
    }
    void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light).catch(() => undefined);
  };

  const [currentSource, setCurrentSource] = useState(route.params?.source || 'wardrobe');
  // Anchor item passed from MyClosetScreen — when set, every generated outfit
  // must include this item locked into its slot.
  const baseItemId: string | undefined = route.params?.baseItemId;
  const baseItem: { id: string; imageUrl?: string; name?: string; type?: string; macroCategory?: string; color?: string; category?: string; brand?: string; description?: string } | undefined = route.params?.baseItem;
  // Calendar planning context — when navigated from OutfitCalendar's
  // "Plan Outfit", this holds the target day (YYYY-MM-DD). The AI flow
  // then acts as a travel/day planner: results default to saving back
  // to that day.
  const planningDateKey: string | undefined = typeof route.params?.calendarDate === 'string'
    ? route.params.calendarDate
    : undefined;
  const planningDate = React.useMemo(
    () => parseCalendarDate(planningDateKey),
    [planningDateKey],
  );
  const { t, i18n } = useTranslation();
  // ── Quiz-oriented defaults ──────────────────────────────────────────
  // When the user arrives from the Style Quiz, the generator orients on
  // their quiz personality instead of a hardcoded fallback.
  const quizPersonality = useStylePreferenceStore((s) => s.preferences.stylePersonality);
  const stylistPreferences = useStylePreferenceStore((s) => s.preferences);
  const quizOccasions = useStylePreferenceStore((s) => s.preferences.primaryOccasions);
  const quizStyleDefault = useMemo(
    () => mapQuizStyleToAiStyle(
      typeof route.params?.initialStyle === 'string' && route.params.initialStyle
        ? route.params.initialStyle
        : quizPersonality,
    ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [quizPersonality],
  );
  const [selectedStyle, setSelectedStyle] = useState<string>(
    typeof route.params?.initialStyle === 'string' && route.params.initialStyle
      ? normalizeStyleId(route.params.initialStyle) === 'business_casual' ? 'classic' : route.params.initialStyle
      : quizStyleDefault,
  );
  // Keep in sync if the quiz completes while this screen is mounted.
  useEffect(() => {
    if (typeof route.params?.initialStyle !== 'string') {
      setSelectedStyle(quizStyleDefault);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [quizStyleDefault]);
  const [loading, setLoadingState] = useState(false);
  const [outfits, setOutfits] = useState<GeneratedOutfit[]>([]);
  const [acknowledgedOutfits, setAcknowledgedOutfits] = useState<GeneratedOutfit[] | null>(null);
  const hadLoadingBeforeOutfitsRef = React.useRef(false);
  const reducedMotion = useReducedMotion() ?? false;

  const setLoading = useCallback((next: boolean) => {
    if (next) {
      hadLoadingBeforeOutfitsRef.current = true;
      setAcknowledgedOutfits(null);
    }
    setLoadingState(next);
  }, []);

  useEffect(() => {
    if (loading) {
      hadLoadingBeforeOutfitsRef.current = true;
      setAcknowledgedOutfits(null);
    } else if (outfits.length === 0) {
      setAcknowledgedOutfits(null);
    }
  }, [loading, outfits.length]);

  const candidateRevealPreviews = useMemo(
    () =>
      outfits.length > 0 &&
      hadLoadingBeforeOutfitsRef.current &&
      acknowledgedOutfits !== outfits &&
      !reducedMotion
        ? extractResolvedOutfitPreviews(outfits as any)
        : undefined,
    [acknowledgedOutfits, outfits, reducedMotion],
  );

  const isRevealingOutfits = Boolean(candidateRevealPreviews && candidateRevealPreviews.length > 0);
  const resolvedRevealPreviews = isRevealingOutfits ? candidateRevealPreviews : undefined;

  useEffect(() => {
    if (!isRevealingOutfits) return;
    const timer = setTimeout(() => {
      hadLoadingBeforeOutfitsRef.current = false;
      setAcknowledgedOutfits(outfits);
    }, 1050);
    return () => clearTimeout(timer);
  }, [isRevealingOutfits, outfits]);

  const makerPhase = resolveMakerScreenPhase({
    loading,
    outfitsCount: outfits.length,
    isRevealingOutfits,
  });

  // Results-screen state belongs to exactly one deck. Reset (and abort any
  // in-flight swap) whenever the deck is cleared or a new request replaces it.
  const deckIsEmpty = outfits.length === 0;
  const deckRequestId = outfits[0]?.generationRequestId;
  useEffect(() => {
    swapAbortRef.current?.abort();
    swapAbortRef.current = null;
    setSwappingSlotKey(null);
    setSwapUndoMap({});
    setSwapExcludedByLook({});
    setSwapErrorByLook({});
    setSwapBudgetWarnByLook({});
    setExpandedNoteIds({});
    setInspectedItem(null);
    // The partial-deck note is published together with a new deck, so only
    // clear it when the deck is emptied.
    if (deckIsEmpty) setInventoryNote(null);
  }, [deckIsEmpty, deckRequestId]);
  useEffect(() => () => { swapAbortRef.current?.abort(); }, []);

  // Switching languages re-renders static labels via t(), but stored result
  // copy (descriptions, tips) was localized at generation time. Re-derive it
  // from the stored garments so the result screen refreshes without a new
  // paid generation request. Concept titles already resolve at render time.
  const resultLanguage = i18n.language;
  useEffect(() => {
    setOutfits(current => {
      if (!current.length) return current;
      let changed = false;
      const next = current.map(look => {
        const items = (look.items || []) as any[];
        if (!items.length || !look.stylingStyle) return look;
        const ctx = stylingContext({
          style: look.stylingStyle,
          occasion: look.stylingOccasion || '',
          request: look.stylingRequest || '',
          weather: look.weather,
        });
        const description = outfitDescription(look, items, ctx);
        const tips = look.serverTips
          ? (look.stylingTips || '')
          : distinctStylingTips(description, stylingCopyParts(items, ctx).tips).join(' ');
        if (description === look.description && tips === (look.stylingTips || '')) return look;
        changed = true;
        return { ...look, description, stylingTips: tips };
      });
      return changed ? next : current;
    });
  }, [resultLanguage]);
  const [resultBudget, setResultBudget] = useState<ReturnType<typeof parseBudgetFromText>>(null);
  const [error, setError] = useState('');
  // Public App Store builds stay on Stylist 5. Explicitly configured
  // TestFlight builds use the authenticated Stylist 6 cloud endpoint while
  // retaining the same non-developer UI and no loopback bridge.
  const [devEngine, setDevEngine] = useState<DevEngine>(STYLIST6_CLOUD_ENABLED ? 'stylist6cloud' : 'stylist5');
  // The isolated Stylist 6 beta is a REAL photo-judged personal stylist,
  // not a deterministic 3-card filler. Enable independent full-outfit vision
  // by default ONLY when the authenticated Stylist 6 cloud beta is active.
  // Production Stylist 5 is unchanged; the QA switch can still disable it.
  // A partial model-approved deck is more truthful than three unreviewed
  // outfits passed off as an excellent fashion recommendation.
  const [nvidiaVisual, setNvidiaVisual] = useState(STYLIST6_CLOUD_ENABLED);
  // In __DEV__ simulator builds with EXPO_PUBLIC_STYLIST6_DEV_BRIDGE=true,
  // default on mount to the local V3 Visual-First dev bridge ('stylist6')
  // with visual photography critique ON unless the developer manually switches
  // to 'stylist6cloud' or 'stylist5'. TestFlight & production builds never
  // enter this branch.
  useEffect(() => {
    if (STYLIST6_DEV_ENABLED) {
      setDevEngine(defaultStylist6DevEngine());
      setNvidiaVisual(STYLIST6_DEFAULT_VISUAL_ENABLED);
    }
  }, []);
  const [devDiagExpanded, setDevDiagExpanded] = useState(false);
  // Actual engine that produced the visible deck (or null before/after).
  const [lastEngineVersion, setLastEngineVersion] = useState<string | null>(null);
  const [lastEngineDetail, setLastEngineDetail] = useState<string | null>(null);
  // Dev-only: real failure code of the last failed generation.
  const [lastFailureCode, setLastFailureCode] = useState<string | null>(null);
  const displayRates = useUzsDisplayRates();
  const [userPrompt, setUserPrompt] = useState('');
  const [budgetAmount, setBudgetAmount] = useState('');
  const [budgetCurrency, setBudgetCurrency] = useState<'UZS' | 'USD' | 'EUR' | 'GBP'>('UZS');
  const promptRef = React.useRef(userPrompt);
  // Chip taps are the live dress-code. Stale comment text ("date night, old
  // money") must not override a later Casual/Formal chip — Maestro and
  // humans both hit this after a previous generate.
  const commentEditedRef = React.useRef(false);
  const reconcilePromptForChips = (style: string | undefined, occasion: string | undefined) => {
    const current = String(promptRef.current || userPrompt || '');
    const next = reconcileStylistBriefWithChips(current, style, occasion);
    if (next !== current) {
      promptRef.current = next;
      setUserPrompt(next);
    }
  };
  // Per-tap nonce so every Generate press rotates pool picks differently.
  // Without this, deterministic (i+offset)%len returns the SAME 3 outfits
  // on every tap — the "every time the same outfit" bug.
  const generationNonce = React.useRef(0);
  const generationRequest = React.useRef<AbortController | null>(null);
  useEffect(() => () => { generationRequest.current?.abort(); }, []);
  // ── New staged Create flow ──────────────────────────────────────────
  // Step 1 "create": source (wardrobe / new clothing) + style (quiz-oriented).
  // Step 2 "occasion": small "Where are you going?" input.
  // On Generate the whole setup block animates out (exit animation) and
  // the AI thinking view takes over on the SAME page.
  const [selectedOccasion, setSelectedOccasion] = useState<string | undefined>(
    Array.isArray(quizOccasions) && quizOccasions.length > 0 ? quizOccasions[0] : undefined,
  );
  // Occasion dropdown: 2 chips visible, rest behind a "More" toggle.
  // Collapsed by default — user expands explicitly via "More".
  const [showAllOccasions, setShowAllOccasions] = useState(false);
  const [showAllStyles, setShowAllStyles] = useState(false);
  const [collectionPickerVisible, setCollectionPickerVisible] = useState(false);
  const [pendingSaveOutfit, setPendingSaveOutfit] = useState<GeneratedOutfit | null>(null);
  const insets = useSafeAreaInsets();


  // ── Weather State ─────────────────────────────────────────────────
  const [weather, setWeather] = useState<{ temp: number; condition: string; icon?: string; city?: string } | undefined>(undefined);

  // ── Calendar Modal State ──────────────────────────────────────────
  const [calendarVisible, setCalendarVisible] = useState(false);
  const [calendarOutfit, setCalendarOutfit] = useState<GeneratedOutfit | null>(null);
  const [calendarDate, setCalendarDate] = useState<Date>(() => planningDate ?? new Date());

  // Keep the save-to-calendar picker in sync when arriving from
  // OutfitCalendar's "Plan Outfit" with a target day.
  useEffect(() => {
    if (planningDate) setCalendarDate(planningDate);
  }, [planningDateKey]);

  // Planned-state for the Calendar button: re-read stored day logs when the
  // results screen appears and every time the calendar picker closes.
  useEffect(() => {
    if (makerPhase !== 'results' || calendarVisible) return;
    let active = true;
    void (async () => {
      try {
        const logs = await readCalendarLogs();
        if (!active) return;
        const today = localDateKey(new Date());
        const next: Record<string, string> = {};
        for (const [dateKey, log] of Object.entries(logs || {})) {
          if (dateKey < today) continue;
          const comboKey = outfitComboKey(((log as any)?.items || []) as any[]);
          if (comboKey && (!next[comboKey] || dateKey < next[comboKey])) next[comboKey] = dateKey;
        }
        setPlannedDateByCombo(next);
      } catch {
        // Planned badge is best-effort; the calendar itself stays authoritative.
      }
    })();
    return () => { active = false; };
  }, [makerPhase, calendarVisible]);

  const D = useDesignTokens();

  // Wardrobe Items State
  const [wardrobeItems, setWardrobeItems] = useState<any[]>([]);

  // Use the live catalog from Supabase (all sources: Zara + Massimo Dutti)
  const {
    items: liveShopCatalog,
    loading: shopCatalogLoading,
    error: shopCatalogError,
    hasMore: shopCatalogHasMore,
  } = useShopCatalog({
    enabled: true,
    source: 'all',
    discovery: true,
  });

  const [totalCatalogCount, setTotalCatalogCount] = useState<number | null>(() => {
    if (
      cachedActiveShopCatalogCount &&
      Date.now() - cachedActiveShopCatalogCount.fetchedAt < SHOP_CATALOG_COUNT_CACHE_TTL_MS
    ) {
      return cachedActiveShopCatalogCount.value;
    }
    return null;
  });

  useEffect(() => {
    if (currentSource !== 'shop') return;
    if (
      cachedActiveShopCatalogCount &&
      Date.now() - cachedActiveShopCatalogCount.fetchedAt < SHOP_CATALOG_COUNT_CACHE_TTL_MS
    ) {
      setTotalCatalogCount(cachedActiveShopCatalogCount.value);
      return;
    }
    let active = true;
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutId = controller
      ? setTimeout(() => {
          try {
            controller.abort();
          } catch {
            // no-op
          }
        }, 10000)
      : null;

    const fetchCatalogCount = async () => {
      try {
        const table = supabase?.from?.('shop_catalog');
        if (!table || typeof table.select !== 'function') return;
        const selected = table.select('id', { count: 'exact', head: true });
        if (!selected || typeof selected.eq !== 'function') return;
        let query = selected.eq('is_active', true);
        if (
          controller &&
          query &&
          typeof (query as { abortSignal?: (signal: AbortSignal) => unknown }).abortSignal === 'function'
        ) {
          query = (query as { abortSignal: (signal: AbortSignal) => typeof query }).abortSignal(
            controller.signal,
          );
        }
        const res = await query;
        if (!active || !res || res.error) return;
        if (
          typeof res.count === 'number' &&
          Number.isFinite(res.count) &&
          Number.isInteger(res.count) &&
          res.count > 0
        ) {
          cachedActiveShopCatalogCount = { value: res.count, fetchedAt: Date.now() };
          if (isMounted.current) setTotalCatalogCount(res.count);
        }
      } catch {
        // Best-effort count only; falls back cleanly to liveShopMapped.length + shopCatalogHasMore.
      } finally {
        if (timeoutId) clearTimeout(timeoutId);
      }
    };
    void fetchCatalogCount();
    return () => {
      active = false;
      if (timeoutId) clearTimeout(timeoutId);
      try {
        controller?.abort();
      } catch {
        // no-op
      }
    };
  }, [currentSource]);

  // Surface catalog fetch failures in dev logs — an empty live catalog with
  // a hidden error is what silently degrades outfits to static items.
  useEffect(() => {
    if (__DEV__ && shopCatalogError) readinessLogger.debug(String('[AIOutfitmaker] shop_catalog fetch error:'), [shopCatalogError]);
  }, [shopCatalogError]);

  // Map the new catalog format into what the outfit generator expects
  // Key fix: use the shared shopRowMacro so a blazer stays a layer even
  // though it shares garmentType 'upper_body' with shirts — and so explicit
  // lower_body/shoes rows are never demoted by description keywords
  // ("belt loops" must not erase suit pants). Without the shared rule, ALL
  // upper_body items become 'top' and layering collapses to 3 slots.
  const liveShopMapped = React.useMemo(
    // Nameless feed rows render as raw ids on cards — drop them at the pool
    // root (wardrobe items are never filtered: user naming is sacred).
    () => liveShopCatalog
      .map((item) => mapShopCatalogRow(item as any))
      .filter((it: any) => hasUsableProductName(it.name, it.id)),
    [liveShopCatalog],
  );

  const thinkingAnchorProp = useMemo(() => {
    if (!baseItemId && !baseItem) return undefined;
    const anchorSource = baseItem
      || (baseItemId
        ? (wardrobeItems as any[]).find((it) => String(it?.id) === String(baseItemId))
          || (useWardrobeStore.getState().items as any[]).find((it) => String(it?.id) === String(baseItemId))
        : undefined);
    const id = String(anchorSource?.id || baseItemId || '');
    if (!id) return undefined;
    const rawImage = anchorSource?.imageUrl ?? (anchorSource as any)?.image;
    const image = usableProductImageUri(rawImage);
    return {
      id,
      name: anchorSource?.name || (anchorSource as any)?.type || (anchorSource as any)?.subCategory,
      macroCategory: anchorSource?.macroCategory,
      ...(image ? { image } : {}),
    };
  }, [baseItem, baseItemId, wardrobeItems]);

  const thinkingClothingItems = useMemo(() => {
    const rawPool = currentSource === 'shop' ? liveShopMapped : (wardrobeItems as any[]);
    if (!Array.isArray(rawPool) || rawPool.length === 0) return [];

    const buckets: Record<'top' | 'outerwear' | 'bottom' | 'shoes' | 'other', {
      id: string;
      image: string;
      name?: string;
      type?: string;
      category?: string;
      macroCategory?: string;
    }[]> = {
      top: [],
      outerwear: [],
      bottom: [],
      shoes: [],
      other: [],
    };
    const seen = new Set<string>();

    for (const item of rawPool) {
      if (!item) continue;
      const uri = usableProductImageUri((item as any).image ?? (item as any).imageUrl);
      if (!uri || seen.has(uri)) continue;
      seen.add(uri);
      const entry = {
        id: String((item as any).id || uri),
        image: uri,
        name: (item as any).name,
        type: (item as any).type ?? (item as any).subCategory,
        category: (item as any).category,
        macroCategory: (item as any).macroCategory,
      };
      const macro = String((item as any).macroCategory || '').trim().toLowerCase();
      if (macro === 'top' || macro === 'outerwear' || macro === 'bottom' || macro === 'shoes') {
        buckets[macro].push(entry);
      } else {
        const text = `${entry.type || ''} ${entry.category || ''} ${entry.name || ''}`.toLowerCase();
        if (/\b(?:(?:shoe|sneaker|boot|loafer|sandal|trainer|heel|mule|slipper|oxford)s?|derby|derbies|footwear)\b/.test(text)) {
          buckets.shoes.push(entry);
        } else if (/\b(?:(?:pant|trouser|jean|chino|short|skirt|bottom|jogger|legging)s?|lower[_\s-]?body)\b/.test(text)) {
          buckets.bottom.push(entry);
        } else if (/\b(?:(?:jacket|coat|blazer|cardigan|sweater|knit|hoodie|vest|bomber|parka|overcoat|pullover|layer)s?|trench(?:es)?|outerwear)\b/.test(text)) {
          buckets.outerwear.push(entry);
        } else if (/\b(?:(?:shirt|tee|t-shirt|polo|blouse|top|henley|camisole)s?|upper[_\s-]?body)\b/.test(text)) {
          buckets.top.push(entry);
        } else {
          buckets.other.push(entry);
        }
      }
    }

    const isSupabaseStorage = (uri: string) => /supabase\.co\/storage/i.test(uri);
    const order = ['top', 'outerwear', 'bottom', 'shoes', 'other'] as const;
    for (const slot of order) {
      buckets[slot].sort(
        (a, b) => Number(isSupabaseStorage(b.image)) - Number(isSupabaseStorage(a.image)),
      );
    }

    const interleaved: typeof buckets.top = [];
    let round = 0;
    while (interleaved.length < 36) {
      let pushed = false;
      for (const slot of order) {
        if (round < buckets[slot].length) {
          interleaved.push(buckets[slot][round]);
          pushed = true;
          if (interleaved.length >= 36) break;
        }
      }
      if (!pushed) break;
      round += 1;
    }
    return interleaved;
  }, [currentSource, liveShopMapped, wardrobeItems]);

  useEffect(() => {
    if (loading) return;
    const candidateUris = [
      ...(thinkingAnchorProp?.image ? [thinkingAnchorProp.image] : []),
      ...thinkingClothingItems.map((it) => it.image),
    ]
      .filter((uri): uri is string => Boolean(uri) && /^https?:\/\//i.test(uri))
      .slice(0, 24);
    if (candidateUris.length === 0) return;

    const headerUris: string[] = [];
    const plainUris: string[] = [];
    for (const uri of candidateUris) {
      const source = productImageLoadSource(uri);
      if (source.headers) {
        headerUris.push(uri);
      } else {
        plainUris.push(uri);
      }
    }
    if (headerUris.length > 0) {
      Promise.resolve(
        ExpoImage.prefetch(headerUris, {
          cachePolicy: 'memory-disk',
          headers: { Accept: 'image/jpeg' },
        }),
      ).catch(() => {});
    }
    if (plainUris.length > 0) {
      Promise.resolve(ExpoImage.prefetch(plainUris, 'memory-disk')).catch(() => {});
    }
  }, [loading, thinkingAnchorProp, thinkingClothingItems]);

  // Prevent setState after unmount
  const isMounted = React.useRef(true);
  const fallbackTimer = React.useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    isMounted.current = true;
    
    let active = true;
    if (currentSource === 'wardrobe') loadWardrobeItems(() => active);
    else setWardrobeItems([]);
    
    return () => {
      active = false;
      isMounted.current = false;
      if (fallbackTimer.current) clearTimeout(fallbackTimer.current);
    };
  // baseItemId/baseItem included: anchor must survive source switches
  // (wardrobe ↔ shop) without losing the lock.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentSource, baseItemId]);

  const loadWardrobeItems = async (isActive: () => boolean) => {
    try {
      // New clothing comes from the Edge catalog search; no local catalog
      // page needs to enter the generation pool.
      if (currentSource === 'shop') {
        if (!isMounted.current || !isActive()) return;
        setWardrobeItems([]);
        return;
      }

      // ── Wardrobe mode: prefer Zustand useWardrobeStore items, then Supabase, then AsyncStorage ──
      let items: any[] = [];

      try {
        const storeItems = useWardrobeStore.getState().items;
        if (storeItems && storeItems.length > 0) {
          items = storeItems.map((item: any) => {
            const rawType = item.subCategory || item.category || '';
            const rawName = item.name || item.subCategory || '';
            const computedMacro = getBackendMacroCategory(rawType, item.category || '', rawName);
            return {
              id: item.id,
              isWardrobe: true,
              type: rawType || 'Clothing Piece',
              category: item.category || rawType || 'tops',
              macroCategory: computedMacro,
              subCategory: item.subCategory || undefined,
              color: item.primaryColor || 'neutral',
              brand: item.brand || '',
              name: rawName || t('common.clothingItem'),
              description: item.description || rawName || '',
              image: item.imageUrl || '',
              imageUrl: item.imageUrl || '',
            };
          });
        }
      } catch (storeError) {
        console.warn('[AIOutfitmaker] Failed to load Zustand store items:', storeError);
      }

      // Fall back to direct Supabase query if store was empty/failed
      if (items.length === 0) {
        try {
          const { data: sessionData } = await supabase.auth.getSession();
          const userId = sessionData?.session?.user?.id;

          if (userId) {
            const { data: remoteItems, error } = await supabase
              .from('clothing_items')
              .select('*')
              .eq('user_id', userId)
              .order('created_at', { ascending: false });

            if (error) throw error;

            items = (remoteItems || []).map((item: any) => {
              const rawType = item.type || item.sub_category || item.category || '';
              const rawName = item.name || item.type || '';
              const computedMacro = getBackendMacroCategory(rawType, item.category || '', rawName);
              return {
                id: item.id,
                isWardrobe: true,
                type: rawType || 'Clothing Piece',
                category: item.category || rawType || 'tops',
                macroCategory: computedMacro,
                subCategory: item.sub_category || undefined,
                color: Array.isArray(item.color) ? item.color[0] : (item.primary_color || 'neutral'),
                brand: item.brand || '',
                name: rawName || t('common.clothingItem'),
                description: item.description || rawName || '',
                image: item.image_url || '',
                imageUrl: item.image_url || '',
              };
            });
          }
        } catch (remoteError) {
          console.warn('[AIOutfitmaker] Failed to load Supabase wardrobe, falling back to local storage:', remoteError);
        }
      }

      // Fall back to AsyncStorage directly
      if (items.length === 0) {
        const data = await AsyncStorage.getItem('myWardrobeItems');
        items = data ? JSON.parse(data).map((it: any) => ({ ...it, isWardrobe: true })) : [];
      }

      // Normalise image/imageUrl so both fields are always populated
      items = items.map((i: any) => ({
        ...i,
        image: i.image || i.imageUrl,
        imageUrl: i.imageUrl || (typeof i.image === 'string' ? i.image : undefined),
      }));

      // Drop items with no usable image
      items = items.filter((i: any) => i && (i.imageUrl || typeof i.image === 'string'));

      // Prepend/inject the anchor item (baseItem) if provided but not in items pool.
      // This guarantees that "build around this item" always has the selected item,
      // even if the user has no other saved items or sync is lagging!
      if (baseItem && baseItemId && !items.some(i => i.id === baseItemId)) {
        if (__DEV__) readinessLogger.debug(String('[AIOutfitmaker] Injected baseItem into wardrobe pool:'), [baseItemId]);
        const rawType = baseItem.type || baseItem.category || '';
        const rawName = baseItem.name || baseItem.type || '';
        const computedMacro = getBackendMacroCategory(rawType, baseItem.category || '', rawName);
        items.unshift({
          id: baseItemId,
          isWardrobe: true,
          type: rawType || 'Clothing Piece',
          category: baseItem.category || rawType || 'tops',
          macroCategory: computedMacro,
          subCategory: undefined,
          color: baseItem.color || 'neutral',
          brand: baseItem.brand || '',
          name: rawName || t('common.clothingItem'),
          description: baseItem.description || rawName || '',
          image: baseItem.imageUrl || '',
          imageUrl: baseItem.imageUrl || '',
        });
      }

      // Wardrobe mode = Supabase clothing only. Do NOT merge shop catalog
      // here — mixing shop items is what produced classic-m-*/shop_*
      // outfits when the user asked for wardrobe outfits. Shop mode has
      // its own branch above and never reaches this code.

      if (!isMounted.current || !isActive()) return;
      setWardrobeItems(items.map((item: any, index: number) => ({
        ...item,
        // For personal wardrobe items that have no real id, generate a stable key.
        // For shop items merged here, preserve their real UUID.
        id: item.id || `local_item_${index}_${item.type || item.category || 'unknown'}`,
        isWardrobe: item.isWardrobe ?? false,
        type: item.type || item.category || 'Clothing Piece',
        imageUrl: item.imageUrl || (typeof item.image === 'string' ? item.image : undefined) || '',
        name: item.name || item.type || t('common.clothingItem'),
        description: item.description || item.name || '',
      })));
    } catch (e) {
      console.warn('Failed to load wardrobe', e);
    }
  };


  // ── Weather Fetch ────────────────────────────────────────────────
  const fetchWeather = async () => {
    try {
      const { status } = await Location.requestForegroundPermissionsAsync();
      if (status !== 'granted') {
        setWeather(undefined);
        return;
      }
      const loc = await Location.getCurrentPositionAsync({});
      const { latitude, longitude } = loc.coords;
      const response = await fetch(
        `${Config.weather.baseUrl}/weather?lat=${latitude}&lon=${longitude}&units=metric&appid=${Config.weather.apiKey}`
      );
      const data = await response.json();
      if (data.main && data.weather) {
        setWeather({
          temp: Math.round(data.main.temp),
          condition: data.weather[0].description,
          icon: data.weather[0].icon,
          city: data.name,
        });
        return;
      }
    } catch (e) {
      console.warn('Weather fetch error', e);
    }
    setWeather(undefined);
  };

  useEffect(() => {
    fetchWeather();
  }, []);

  const candidatePool = useMemo(() => {
    if (currentSource !== 'wardrobe') return [];
    const sourcePool = (wardrobeItems || []).filter((it: any) => it?.isWardrobe === true);
    const seen = new Set<string>();
    const pool: any[] = [];
    for (const it of sourcePool) {
      const key = String((it as any)?.id || (it as any)?.imageUrl || (it as any)?.name || '');
      if (!key || seen.has(key)) continue;
      seen.add(key);
      pool.push(it);
    }

    // Helper: prefer an item's own macroCategory (canonicalized) over the
    // keyword-based fallback. Keeps items whose type/category are raw
    // garmentType strings (`upper_body`, `lower_body`) from being dropped.
    const resolveMacroCategory = (it: any): string => {
      const ownCanonical = canonicalizeMacroCategory(it?.macroCategory || '');
      if (ownCanonical !== 'other') return ownCanonical;
      // Shop rows were classified upstream WITH the structured zone
      // (inferShopRowMacro): macroCategory 'other' = accessory or a
      // zone-vs-name conflict (md-uz-62899803 — lower_body zone + trousers
      // photo + stolen "suit blazer" name). Name-only resurrection here is
      // what put that trousers into the LAYER tile — keep shop 'other' dropped.
      if (it?.isShopItem) return 'other';
      return getBackendMacroCategory(it?.type || '', it?.category || '', it?.name || '');
    };

    const mapped = pool.map((it: any) => {
      const image = (typeof it.image === 'string' ? it.image : undefined) || it.imageUrl || '';
      const imageUrl = it.imageUrl || (typeof it.image === 'string' ? it.image : '');
      return {
        id: it.id || it.imageUrl || it.name,
        name: it.name || it.type || 'Item',
        description: it.description, material: it.material, pattern: it.pattern,
        image,
        imageUrl,
        type: it.type || it.category || 'top',
        macroCategory: resolveMacroCategory(it),
        color: it.color || 'neutral',
        brand: it.brand || '',
        isWardrobe: it.isWardrobe ?? false,
        isShopItem: it.isShopItem ?? false,
        shopUrl: it.shopUrl || undefined,
        price: typeof it.price === 'number' ? it.price : undefined,
        currency: it.currency,
        // Precomputed once here — pickCandidate scanned this regex per
        // candidate per slot (~10 full-pool regex sweeps per outfit).
        _hasImage: REAL_IMAGE_RE.test(image || imageUrl),
      };
    }).sort((a, b) => (b.isWardrobe ? 1 : 0) - (a.isWardrobe ? 1 : 0));
    return mapped;
  }, [currentSource, wardrobeItems]);

  const availableStyles = aiStyles.filter(style => style.id !== 'business_casual');
  const availableOccasions = OCCASION_PRESETS;

  const getCalendarOccasion = (styleId?: string) => resolveCalendarOccasion(selectedOccasion, styleId);

  const COLLECTION_CATEGORIES: Array<{ id: string; label: string; icon: string }> = [
    { id: 'casual', label: t('outfitMaker.casual'), icon: 'sunny' },
    { id: 'work', label: t('outfitMaker.work'), icon: 'briefcase' },
    { id: 'formal', label: t('outfitMaker.formal'), icon: 'shirt' },
    { id: 'sport', label: t('outfitMaker.sport'), icon: 'fitness' },
    { id: 'date', label: t('outfitMaker.date'), icon: 'heart' },
    { id: 'travel', label: t('outfitMaker.travel'), icon: 'airplane' },
  ];

  // ── Save Outfit to Closet ─────────────────────────────────────────
  // When launched from the trip/calendar planner (planningDateKey), this
  // is a *connected* save: the outfit is stored in the closet AND linked
  // to the trip day (outfitLogs) so the Trips tab / packing list updates
  // and the user gets a visible confirmation + a way back.
  const persistOutfitToTripDay = async (outfit: GeneratedOutfit, dateKey: string, occasion: string) => {
    const mappedItems = stylistCalendarItems(outfit.items,outfit.compositionProtocol);
    const log = createOutfitLog(dateKey, mappedItems, occasion);
    let updated = false;
    await updateCalendarLogs(logs => {
      updated = Boolean(logs[dateKey]);
      logs[dateKey] = log;
    });
    return { updated };
  };

  const saveOutfitToCloset = async (outfit: GeneratedOutfit, collectionCategory?: string) => {
    const itemIds = outfit.items
      .map((item) => String(item.id || item.image))
      .filter(Boolean);
    if (itemIds.length === 0) {
      Alert.alert(t('outfitMaker.cannotSave'), t('outfitMaker.noValidItems'));
      return;
    }

    const revision = authEvents.getRevision();
    const store = useWardrobeStore.getState();
    const occasion = collectionCategory || getCalendarOccasion(selectedStyle);
    // Connected save targets the trip day; standalone saves use today.
    const connectedDateKey = planningDateKey ?? null;
    const newOutfitId = store.addOutfit({
      compositionProtocol:outfit.compositionProtocol,
      userId: useAuthStore.getState().user?.id || '',
      itemIds,
      occasion,
      generatedBy: 'ai',
      previewImageUrl: typeof outfit.mainImage === 'string' ? outfit.mainImage : undefined,
      reasoning: outfit.description,
      style: selectedStyle,
      savedFrom: 'ai-maker',
      snapshotItems: outfit.items
        .map((item: any) => ({
          id: String(item.id || item.image),
          image: String(item.imageUrl || item.image || ''),
          category: item.macroCategory || item.category,
          name: item.name,
        }))
        .filter((s: any) => s.image.length > 0)
        .slice(0, 4),
    } as any);

    if(!newOutfitId){Alert.alert(t('outfitMaker.cannotSave'),t('outfitMaker.noValidItems'));return;}
    let confirmedOutfit = outfit;
    const snapshotItems = outfit.items.map(item => ({ id: String(item.id || item.image), type: item.type || 'Clothing Piece', category: item.category, macroCategory: item.macroCategory,
      image: item.image, imageUrl: item.imageUrl, name: item.name }));
    try {
      const confirmedItems = await saveCloudOutfit({
        id: newOutfitId,
        items: snapshotItems,compositionProtocol:outfit.compositionProtocol,
        date: connectedDateKey ?? localDateKey(new Date()), occasion, caption: outfit.description || '',
      });
      if (revision !== authEvents.getRevision()) return;
      const replacements = confirmedImageReplacements(snapshotItems, confirmedItems);
      confirmedOutfit = replaceGeneratedOutfitImages(outfit, replacements);
      useWardrobeStore.setState(state => ({
        outfits: state.outfits.map(look => replaceSavedOutfitImages(look, replacements)),
        dailySuggestion: state.dailySuggestion ? { ...state.dailySuggestion,
          outfit: replaceSavedOutfitImages(state.dailySuggestion.outfit, replacements),
        } : state.dailySuggestion,
      }));
      setOutfits(current => current.map(look => replaceGeneratedOutfitImages(look, replacements)));
      store.saveOutfit(newOutfitId, collectionCategory, 'ai-maker');
    } catch {
      if (revision === authEvents.getRevision()) Alert.alert(t('common.error'), t('wardrobeItems.failedSaveChanges'));
      return;
    }

    Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);

    // Connected (trip planner) save: also link the outfit to the trip day
    // so Calendar + Trips packing list update immediately.
    if (connectedDateKey) {
      let updated = false;
      try {
        ({ updated } = await persistOutfitToTripDay(confirmedOutfit, connectedDateKey, occasion));
      } catch (err) {
        console.warn('[AIOutfitmaker] Failed to link saved outfit to trip day:', err);
        Alert.alert(t('common.error'), t('calendar.persistenceError'));
        return;
      }
      const dateLabel = planningDate ? formatPlanningDate(planningDate) : connectedDateKey;
      const goBackToPlanner = () => {
        if ((navigation as any)?.goBack) {
          (navigation as any).goBack();
        }
      };
      Alert.alert(
        updated
          ? t('outfitMaker.savedToTripUpdated', { defaultValue: 'Trip outfit updated for {{date}}', date: dateLabel })
          : t('outfitMaker.savedToTrip', { defaultValue: 'Saved to your trip · {{date}}', date: dateLabel }),
        t('outfitMaker.savedToTripSubtitle', {
          defaultValue: 'Saved to your closet and connected to your trip day calendar + packing list.',
        }),
        [
          { text: t('common.done', { defaultValue: 'Done' }), style: 'cancel', onPress: goBackToPlanner },
          {
            text: t('outfitMaker.viewTrip', { defaultValue: 'View Trip' }),
            onPress: goBackToPlanner,
          },
        ],
      );
      return;
    }

    Alert.alert(t('outfitMaker.saved'), t('outfitMaker.outfitSavedCloset'));
  };

  const openCollectionPickerFor = (outfit: GeneratedOutfit) => {
    setPendingSaveOutfit(outfit);
    setCollectionPickerVisible(true);
  };

  const handleSaveOutfitPress = (outfit: GeneratedOutfit) => {
    // A look that is already saved must not be duplicated by a stray tap;
    // offer the explicit "another collection" path instead.
    if (savedComboKeys.has(outfitComboKey(outfit.items))) {
      Alert.alert(
        t('outfitMaker.alreadySavedTitle', 'Already saved'),
        t('outfitMaker.alreadySavedBody', 'This outfit is already in your closet. Save it to another collection?'),
        [
          { text: t('common.cancel'), style: 'cancel' },
          {
            text: t('outfitMaker.saveAnotherCollection', 'Choose collection'),
            onPress: () => openCollectionPickerFor(outfit),
          },
        ],
      );
      return;
    }
    openCollectionPickerFor(outfit);
  };

  const handleCollectionSelect = async (collectionId: string) => {
    setCollectionPickerVisible(false);
    const outfit = pendingSaveOutfit;
    setPendingSaveOutfit(null);
    if (!outfit) return;
    const lookKey = outfitComboKey(outfit.items);
    // Synchronous guard: two quick taps must never start two saves.
    if (savingLookRef.current) return;
    savingLookRef.current = lookKey;
    setSavingLookKey(lookKey);
    try {
      await saveOutfitToCloset(outfit, collectionId);
    } finally {
      savingLookRef.current = null;
      if (isMounted.current) setSavingLookKey(null);
    }
  };

  const openStoreUrl = async (url: string) => {
    if (!isSafeHttpUrl(url)) {
      Alert.alert(
        t('outfitMaker.storeOpenErrorTitle', 'Could not open store'),
        t('outfitMaker.storeOpenErrorMessage', 'Please try again or open the product in your browser.'),
      );
      return;
    }
    try {
      await Linking.openURL(url);
    } catch (error) {
      console.warn('[stylist-buy] Could not open destination', error);
      Alert.alert(
        t('outfitMaker.storeOpenErrorTitle', 'Could not open store'),
        t('outfitMaker.storeOpenErrorMessage', 'Please try again or open the product in your browser.'),
      );
    }
  };

  // ── Add to Calendar ─────────────────────────────────────────────
  const addToCalendar = async (outfit: GeneratedOutfit, date: Date) => {
    const revision = authEvents.getRevision();
    try {
      const dateStr = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
      const mappedItems = stylistCalendarItems(outfit.items,outfit.compositionProtocol);
      const log = createOutfitLog(dateStr, mappedItems, getCalendarOccasion(selectedStyle));
      const logs = await readCalendarLogs();

      const finishSave = (savedDate: Date) => {
        Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
        setCalendarVisible(false);
        setCalendarOutfit(null);
        const dateLabel = formatPlanningDate(savedDate);
        const goBackToPlanner = () => {
          // When planning a specific calendar/trip day, return to it so the
          // user immediately sees the planned outfit.
          if (planningDateKey && (navigation as any)?.goBack) {
            (navigation as any).goBack();
          }
        };
        // Visible confirmation — saving was previously silent (modal just
        // closed), which felt like "nothing happened".
        Alert.alert(
          t('outfitMaker.savedToCalendar', { defaultValue: 'Saved to {{date}}', date: dateLabel }),
          t('outfitMaker.savedToCalendarSubtitle', {
            defaultValue: 'Your outfit was added to your calendar and trip packing list.',
          }),
          [
            { text: t('common.done', { defaultValue: 'Done' }), style: 'cancel', onPress: goBackToPlanner },
            {
              text: t('outfitMaker.viewCalendar', { defaultValue: 'View Calendar' }),
              onPress: () => {
                if (planningDateKey && (navigation as any)?.goBack) {
                  (navigation as any).goBack();
                } else {
                  (navigation as any)?.navigate?.('Calendar');
                }
              },
            },
          ],
        );
      };

      // Warn before overwriting an existing outfit for this date
      if (logs[dateStr]) {
        Alert.alert(
          t('outfitMaker.outfitExists'),
          t('outfitMaker.replaceOutfit'),
          [
            { text: t('common.cancel'), style: 'cancel' },
            {
              text: t('outfitMaker.replace'),
              style: 'destructive',
              onPress: async () => {
                try {
                  await updateCalendarLogs(current => { current[dateStr] = log; }, revision);
                  finishSave(date);
                } catch {
                  Alert.alert(t('common.error'), t('calendar.persistenceError'));
                }
              },
            },
          ]
        );
        return;
      }

      await updateCalendarLogs(current => {
        if (current[dateStr]) throw new Error('Calendar date changed; confirm replacement again');
        current[dateStr] = log;
      }, revision);
      finishSave(date);
    } catch (e) {
      console.error('Calendar save error', e);
      Alert.alert(t('common.error'), t('calendar.persistenceError'));
    }
  };

  const openCalendarForOutfit = (outfit: GeneratedOutfit) => {
    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
    setCalendarOutfit(outfit);
    // Default to the planned day when arriving from OutfitCalendar.
    setCalendarDate(planningDate ?? new Date());
    setCalendarVisible(true);
  };

  // ── iOS grouped checkmark row (shared by source / occasion / style) ──
  const renderCheckRow = (
    key: string,
    icon: string,
    label: string,
    selected: boolean,
    onPress: () => void,
    showDivider: boolean,
  ) => (
    <View key={key}>
      {showDivider && <View style={styles.rowDivider} />}
      <TouchableOpacity
        testID={`stylistStyle-${key}`}
        activeOpacity={0.7}
        onPress={() => {
          Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
          onPress();
        }}
        style={styles.formRow}
      >
        <View style={styles.formRowIcon}>
          <Ionicons name={icon as any} size={17} color="#173A65" />
        </View>
        <ScaledText style={styles.formRowLabel}>{label}</ScaledText>
        <View style={{ flex: 1 }} />
        {selected && <Ionicons name="checkmark" size={22} color="#0A1931" />}
      </TouchableOpacity>
    </View>
  );

  // ── Generate (same page: setup animates out → thinking fades in) ──
  // Generating unmounts setup → thinking with FadeOutUp → FadeIn.
  // Post-trial gate: consumeOrPaywall auto-redirects to Paywall when the
  // free quota is hit (free aiOutfits = 0 → always locked after trial).
  // NOTE: intentionally NOT useCallback-memoized. A memoized handler
  // closed over the first render's `currentSource`/`wardrobeItems`/`liveShopMapped`
  // (deps were [selectedStyle, selectedOccasion, userPrompt]), so toggling
  // "New clothing" still ran the wardrobe branch with an empty pool —
  // the "Wardrobe insufficient" logs while the UI showed New. A fresh
  // closure every render always sees the latest source + pools.
  const cancelOutfitGeneration = () => {
    generationRequest.current?.abort();
    generationRequest.current = null;
    generationNonce.current += 1;
    setLoading(false);
    setOutfits([]);
    setError('');
  };

  const handleGeneratePress = async (styleOverride?: string) => {
    const gateOwner = authEvents.getUserId(), gateRevision = authEvents.getRevision();
    if (!gateOwner || generationRequest.current) return;
    const controller = new AbortController();
    generationRequest.current = controller;
    const current = () => generationRequest.current === controller && !controller.signal.aborted &&
      gateOwner === authEvents.getUserId() && gateRevision === authEvents.getRevision() && isMounted.current;
    try {
      setLoading(true);
      setError('');
      // The isolated Stylist 6 cloud QA engine enforces an authenticated,
      // server-side entitlement and atomic quota charge. The simulator's
      // local subscription snapshot can be stale when an owner provisions a
      // short-lived QA tier AFTER sign-in. Only the opt-in __DEV__ cloud path
      // skips this redundant *client-side* gate; a free account still gets
      // a real 403 from Supabase and is never granted generation by the app.
      const serverMeteredCloudQA = STYLIST6_CLOUD_ENABLED && devEngine === 'stylist6cloud';
      let ok = serverMeteredCloudQA;
      if (!serverMeteredCloudQA) {
        try { ok = requireFeature('aiOutfits'); } catch { ok = false; }
      }
      if (!current() || !ok) return;
      void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success).catch(() => {});
      if (styleOverride) setSelectedStyle(styleOverride);
      await generateOutfits(styleOverride, controller.signal);
    } catch (err) {
      if (current()) setError(t(err instanceof OutfitGenerationFailure ? err.translationKey : 'outfitMaker.generateFailed'));
    } finally {
      // A cancelled request must not clear a newer retry's loading state.
      if (generationRequest.current === controller) {
        generationRequest.current = null;
        if (isMounted.current) setLoading(false);
      }
    }
  };

  const generateOutfits = async (overrideStyle?: string, cancelSignal?: AbortSignal) => {
    const generationOwner = authEvents.getUserId(), generationRevision = authEvents.getRevision();
    if (!generationOwner) return;
    let generationAccessToken: string | undefined;
    let recencyScope = 'anonymous';
    // Rotation history for the catch-block closest-match fallback.
    let fallbackHistory: Awaited<ReturnType<typeof getRotationHistory>> | undefined;
    let displayedScope: string | undefined;
    let displayedRequestId: string | undefined;
    const useCommentIntent = commentEditedRef.current;
    // A manual chip change must not leak "work, classic" into a new
    // Old Money / Date request. Preserve actual free-form preferences.
    const originalText = String(promptRef.current || userPrompt || '');
    const promptText = useCommentIntent ? originalText
      : reconcileStylistBriefWithChips(originalText, selectedStyle, selectedOccasion);
    const commentIntent = parseStylistIntent(promptText);
    const occasionToUse = (useCommentIntent && commentIntent.occasion) || selectedOccasion;
    const styleToUse = overrideStyle || (useCommentIntent && commentIntent.style) || selectedStyle;
    if (useCommentIntent && commentIntent.style && commentIntent.style !== selectedStyle && !overrideStyle) {
      setSelectedStyle(commentIntent.style);
    }
    if (useCommentIntent && commentIntent.occasion && commentIntent.occasion !== selectedOccasion) {
      setSelectedOccasion(commentIntent.occasion);
    }
    const effectivePrompt = (() => {
      const occasionLabel = OCCASION_PRESETS.find((o) => o.id === occasionToUse)?.label;
      const trimmed = promptText.trim();
      if (occasionLabel && trimmed) return `${occasionLabel}: ${trimmed}`;
      if (occasionLabel) return occasionLabel;
      return trimmed;
    })();
    let selectedBudget: ReturnType<typeof parseBudgetControl>;
    try { selectedBudget = parseBudgetControl(budgetAmount, budgetCurrency); }
    catch {
      setError(t('outfitMaker.invalidBudget', {defaultValue:'Enter a valid budget amount.'}));
      setLoading(false);
      return;
    }
    const textBudget = commentIntent.budget || parseBudgetFromText(promptText);
    const rawShopBudget = selectedBudget || textBudget;
    // Preserve the cap in its original currency. A request-scoped reference
    // snapshot is loaded below only when monetary comparisons need conversion.
    const edgePrompt = stripBudgetFromText(effectivePrompt);
    let shopBudget: ReturnType<typeof parseBudgetFromText> = rawShopBudget;
    const fitsCap = (items: any[]) =>
      !shopBudget || fitsBudgetAmount(outfitShopSpend(items as any[], liveShopMapped, shopBudget?.currency, shopBudget?.fx), shopBudget.amount);
    const resolvedWeather = resolveStylistWeather(promptText, weather);

    if (!isMounted.current) return;
    generationNonce.current += 1;
    // Snapshot the tap's nonce — concurrent double-taps must NOT share one
    // live ref (both runs would read the final value and pick identically).
    // Every normalize/offline call below takes tapNonce explicitly.
    const tapNonce = generationNonce.current;
    const isCurrentGeneration = () => !cancelSignal?.aborted && isMounted.current && generationNonce.current === tapNonce &&
      authEvents.getUserId() === generationOwner && authEvents.getRevision() === generationRevision;
    setLoading(true);
    setError('');
    setOutfits([]);
    setLastEngineVersion(null);
    setLastEngineDetail(null);
    setLastFailureCode(null);

    const selectedClothing: any[] = [];

    const effectiveSource = currentSource;
    if (__DEV__) {
      const liveCount = (liveShopMapped || []).length;
      const wardrobeInPool = (wardrobeItems || []).filter((i: any) => i.isWardrobe === true).length;
      readinessLogger.debug(String(`[AIOutfitmaker] generate tap: rules=${STYLIST_RULES_VERSION} source=${effectiveSource} wardrobeItems=${(wardrobeItems || []).length} (owned=${wardrobeInPool}) liveShop=${liveCount} pool=${candidatePool.length} style=${styleToUse} occasion=${occasionToUse} weather=${JSON.stringify(resolvedWeather)} budget=${JSON.stringify(shopBudget)}`), []);
      if (effectiveSource === 'shop' && wardrobeInPool > 0) readinessLogger.debug(String('[AIOutfitmaker] VIOLATION: wardrobe items inside shop pool!'), []);
    }

    if (currentSource === 'wardrobe') {
      const userOwnedItems = wardrobeItems.filter(i => i.isWardrobe === true);
      const MIN_REQUIRED = baseItemId ? 1 : 3;

      // Pre-compute macro category and score once per item to avoid redundant regex operations
      const userOwnedItemsWithMeta = userOwnedItems.map(i => {
        const mc = canonicalizeMacroCategory(i.macroCategory || getBackendMacroCategory(i.type || '', i.category || '', i.name || ''));
        const score = scoreItemForStyle({
          name: i.name,
          brand: i.brand,
          color: i.color,
          type: i.type,
          macroCategory: i.macroCategory,
        }, normalizeStyleId(styleToUse));
        return { item: i, mc, score };
      });

      const countBaseTops = userOwnedItemsWithMeta.filter(x => x.mc === 'top').length;
      const countOuterwear = userOwnedItemsWithMeta.filter(x => x.mc === 'outerwear').length;
      const countTops = countBaseTops + countOuterwear;
      const countPants = userOwnedItemsWithMeta.filter(x => x.mc === 'bottom').length;
      const countShoes = userOwnedItemsWithMeta.filter(x => x.mc === 'shoes').length;

      const suitableTops = userOwnedItemsWithMeta.filter(x => {
        if (baseItemId && String(x.item.id) === String(baseItemId)) return false;
        return (x.mc === 'top' || x.mc === 'outerwear') && x.score >= 0.35;
      }).map(x => x.item);

      const suitablePants = userOwnedItemsWithMeta.filter(x => {
        if (baseItemId && String(x.item.id) === String(baseItemId)) return false;
        return x.mc === 'bottom' && x.score >= 0.35;
      }).map(x => x.item);

      const suitableShoes = userOwnedItemsWithMeta.filter(x => {
        if (baseItemId && String(x.item.id) === String(baseItemId)) return false;
        return x.mc === 'shoes' && x.score >= 0.35;
      }).map(x => x.item);

      const isUnsuitable = suitableTops.length < MIN_REQUIRED || suitablePants.length < MIN_REQUIRED || suitableShoes.length < MIN_REQUIRED;

      // Wardrobe mode = Supabase clothing only. Never silently switch to
      // shop/static — that produced classic-m-*/shop_* outfits for wardrobe
      // requests. Insufficient wardrobes surface "add items" below instead.
      if (countTops < MIN_REQUIRED || countPants < MIN_REQUIRED || countShoes < MIN_REQUIRED || isUnsuitable) {
        if (__DEV__) readinessLogger.debug(String(`[AIOutfitmaker] Wardrobe insufficient (tops=${countTops} pants=${countPants} shoes=${countShoes}). Staying in wardrobe mode — Supabase clothing only.`), []);
      }
    }

    // Build a clean payload for the backend — strip non-serialisable fields
    // (require() numbers) and ensure every item has macroCategory + imageUrl.
    let payloadItems: any[] = [];
    // Per-tap normalize pool: memoized first page + random slice, collapsed.
    // normalizeTo4Slots MUST draw from this (not the frozen memo), otherwise
    // the random slice only reaches the edge while finals keep recycling the
    // same 100 pool items. Wardrobe taps keep the memoized pool (purity).
    let genPool: any[] = candidatePool;
    let alternativeItems: any[] = [];

    if (effectiveSource === 'shop') {
      // Shop mode has one authority: the authenticated Edge catalog search.
      // Sending a local first page creates stale inventory, duplicate work and
      // a large request without giving the server additional products.
      payloadItems = [];
      genPool = [];
      alternativeItems = [];
    } else {
      // Wardrobe mode: Supabase clothing only — drop anything not owned,
      // so shop/static items can never leak into the edge candidate pool.
      payloadItems = wardrobeItems
        .filter((item: any) => item.isWardrobe !== false)
        .map((item: any) => ({
          id: item.id,
          name: item.name || item.type || t('common.clothingItem'),
          type: item.type || 'top',
          category: item.category || item.type || 'tops',
          color: item.color || 'neutral',
          brand: item.brand || '',
          description: item.description || item.name || '',
          imageUrl: item.imageUrl || (typeof item.image === 'string' ? item.image : '') || '',
          // Same rule as shop mode: a mapped clothing slot is authoritative.
          macroCategory: preferMappedMacro(
            item.macroCategory,
            getBackendMacroCategory(item.type || '', item.category || '', item.name || ''),
          ),
        }));
      // Fail fast with a clear message instead of letting the edge fall
      // back to shop/static and showing non-wardrobe outfits.
      if (payloadItems.length === 0) {
        if (isMounted.current) {
          setError(t('outfitMaker.noOutfitsError', { defaultValue: 'No clothing items found in your wardrobe. Add items first!' }));
          setLoading(false);
        }
        return;
      }
    }

    if (effectiveSource === 'wardrobe') alternativeItems = payloadItems;

    try {
      const budgetCandidates = budgetCandidatesFromText(promptText);
      const mixedLimits = new Set([...budgetCandidates.map(b => b.currency), ...(selectedBudget ? [selectedBudget.currency] : [])]).size > 1;
      // The Edge may discover a different currency beyond the client's first
      // catalog page. Pin one FX snapshot for every budgeted shop request so
      // the local safety check can validate the actual returned products.
      // The local Stylist 6 ranker enforces a same-currency budget itself
      // (pool + admit filter), so a single-currency S6 budget needs no
      // conversion and must not depend on the deployed rates function. The
      // cloud S6 engine enforces the identical same-currency filter
      // server-side. Multi-currency limits and the hosted edge keep the
      // fail-closed fetch.
      const s6SameCurrencyBudget = (
        (STYLIST6_DEV_ENABLED && devEngine === 'stylist6') ||
        (STYLIST6_CLOUD_ENABLED && devEngine === 'stylist6cloud')
      ) && !mixedLimits;
      if ((mixedLimits || (shopBudget && effectiveSource === 'shop')) && !s6SameCurrencyBudget) {
        let fx;
        try { fx = budgetFxContext(await getBudgetRates()); }
        catch { throw new OutfitGenerationFailure('outfitMaker.budgetRatesUnavailable'); }
        if (!isCurrentGeneration()) return;
        shopBudget = (() => {
          const parsed = parseBudgetFromText(promptText, fx);
          const selected = strictestOutfitBudget(selectedBudget, parsed, (budget, currency) =>
            budgetInCurrency({...budget, ...(fx ? {fx} : {})}, currency));
          return selected ? {...selected, ...(fx ? {fx} : {})} : null;
        })();
      } else {
        const selected = strictestOutfitBudget(selectedBudget, textBudget, (budget, currency) =>
          budgetInCurrency(budget, currency));
        shopBudget = selected;
      }
      try {
        const { data: sess } = await supabase.auth.getSession();
        if (!isCurrentGeneration()) return;
        if (sess.session?.user.id !== generationOwner || !sess.session?.access_token) throw new Error('generation_session_unavailable');
        generationAccessToken = sess.session.access_token;
        recencyScope = generationOwner;
        if (__DEV__) readinessLogger.debug(String('[AIOutfitmaker] edge payload:'), [{
          effectiveSource,
          wardrobeState: (wardrobeItems || []).length,
          owned: (wardrobeItems || []).filter((i: any) => i.isWardrobe !== false).length,
          liveShopMapped: (liveShopMapped || []).length,
          payloadItems: (payloadItems || []).length,
          weather: resolvedWeather,
          hasSession: !!sess?.session,
          useProvidedWardrobeOnly: effectiveSource === 'shop',
        }]);
      } catch (_) {
        if (!isCurrentGeneration()) return;
        throw new Error('generation_session_unavailable');
      }
      if (effectiveSource !== 'shop' && (payloadItems || []).length === 0) {
        if (isMounted.current) {
          setError(t('outfitMaker.noOutfitsError', { defaultValue: 'No clothing items found in your wardrobe. Add items first!' }));
          setLoading(false);
        }
        return;
      }

      const scope = rotationScope(recencyScope, effectiveSource, styleToUse, occasionToUse || 'Any');
      const requestId = generationRequestId();
      displayedScope = scope;
      displayedRequestId = requestId;
      // Hoisted for the catch-block fallback below: the closest-match
      // alternative must also prefer looks unlike recently shown ones.
      fallbackHistory = await getRotationHistory(scope);
      const history = fallbackHistory;
      const rotation = displayedRotation(history, baseItemId);
      if (__DEV__) void 0;
      const excludeProductKeys = [...new Set([...history.olderRecentProductKeys,...history.previousDeckProductKeys])];
      // Older hosted functions also understand raw IDs. Never send an empty
      // list while the persisted displayed-product window is populated.
      const excludeItemIds = excludeProductKeys.filter(key => key.startsWith('id:')).map(key => key.slice(3)).filter(id=>id.length<=200).slice(-150);
      if (!isCurrentGeneration() || !generationAccessToken) return;
      const EDGE_TIMEOUT_MS = 120000;
      const requestBody = {
          compositionProtocol: 'optional-layer-v1',
          stylePreferences: styleToUse,
          occasion: occasionToUse || 'Any',
          selectedItemIds: [],
          preferences: withOutfitBudget(useStylePreferenceStore.getState().preferences, shopBudget),
          wardrobeItems: effectiveSource === 'shop' ? [] : payloadItems,
          catalogOnly: effectiveSource === 'shop',
          weather: resolvedWeather,
          limit: 5,
          // The edge asks for a few extra candidates but the user sees three
          // cards. Capacity must be judged against the DISPLAYED deck size,
          // otherwise a 5-candidate request would mark a 3-pair shoe slot
          // "thin" and license repeating shoes on the three visible cards.
          deckTarget: 3,
          allowPartialResults: true,
          prompt: edgePrompt,
          // A locked owned piece remains the anchor; the other slots use the catalog.
          anchorItemId: baseItemId,
          // Catalog mode excludes the user's wardrobe; the server fetches
          // real shop items directly from its current catalog.
          useProvidedWardrobeOnly: effectiveSource === 'shop',
          // Wardrobe mode: tell the edge to build ONLY from Supabase
          // clothing_items + provided wardrobe items — no shop_catalog
          // supplement, no static fill.
          wardrobeOnly: effectiveSource === 'wardrobe',
          // Per-tap salt: the edge fallback rotation is otherwise a pure
          // function of style+occasion, rebuilding identical decks.
          deckSalt: tapNonce,
          // Recently-shown window → edge builds the candidate pool without
          // pieces the user just saw, so each tap surfaces new clothing.
          excludeItemIds,
          rotationScope: scope,
          generationRequestId: requestId,
          language: stylist6Language(i18n.language),
          ...history,
        };
      try { validateOutfitGenerationRequest(requestBody); }
      catch (error) {
        if (error instanceof OutfitRequestError) {
          readinessLogger.info('stylist_admission', {field:error.field,reason:error.reason});
          throw new OutfitGenerationFailure('outfitMaker.invalidRequest','invalid_generation_request','admission');
        }
        throw error;
      }
      // Development Stylist 6 path: the real local ranker over live catalog
      // rows via the loopback bridge. Ranking failures surface below and
      // are never replaced with a Stylist 5 deck.
      const s6Active = STYLIST6_DEV_ENABLED && devEngine === 'stylist6';
      let s6CloudActive = STYLIST6_CLOUD_ENABLED && devEngine === 'stylist6cloud';
      const anchorGuardSource = baseItem || (baseItemId
        ? useWardrobeStore.getState().items.find((it: any) => String(it?.id) === String(baseItemId))
        : undefined);
      const anchorIdentity = anchorGuardSource ? productIdentityOf(anchorGuardSource) : null;
      const anchorImageGuard = anchorIdentity?.imageKey.startsWith('i:')
        ? anchorIdentity.imageKey.slice(2)
        : undefined;
      const anchorNameGuard = anchorIdentity?.nameKey.startsWith('n:')
        ? anchorIdentity.nameKey.slice(2)
        : undefined;
      let data: any;
      let invokeError: any;
      if (s6CloudActive) {
        // Isolated Stylist 6 cloud staging: authenticated proxy -> signed
        // compute -> server-side engine. No client inventory is sent; the
        // server fetches shop and wardrobe rows itself. Failures surface
        // intact and are never replaced with a Stylist 5 deck.
        const s6Personalization = buildStylist6Personalization();
        const cloudBody = {
          request: {
            style: styleToUse,
            occasion: occasionToUse || 'Any',
            brief: edgePrompt,
            weather: resolvedWeather?.temp != null
              ? {temp: resolvedWeather.temp, condition: resolvedWeather.condition || 'clear'}
              : undefined,
            budget: shopBudget ? {amount: shopBudget.amount, currency: shopBudget.currency} : undefined,
            ...s6Personalization,
            recentSignatures: history.recentLookSignatures,
            // Never hard-ban the full historic cross-style catalog in S6:
            // after a few requests it exhausted all good athletic shoes.
            // Exclude the last 4 displayed decks (bounded to 48 entries);
            // older whole-look signatures remain a soft novelty penalty on
            // the backend.
            excludeItemIds: stylist6CloudRecentExclusions(history, baseItemId),
            excludeImageUrls: stylist6CloudRecentImageUrls(history, anchorImageGuard),
            excludeProductNames: stylist6CloudRecentProductNames(history, anchorNameGuard),
            requiredIds: baseItemId ? [baseItemId] : [],
            // baseItemId is always an owned piece (locked from the closet).
            // A locked owned anchor with catalog clothing mirrors the S5
            // semantic "the locked piece stays; the other slots use the
            // catalog" — that is exactly the server's mixed pool. Without an
            // anchor, shop mode stays pure catalog and wardrobe mode stays
            // wardrobe-only.
            sourceMode: (currentSource === 'wardrobe'
              ? 'wardrobe'
              : baseItemId ? 'mixed' : 'catalog') as 'wardrobe' | 'catalog' | 'mixed',
            enableVisual: nvidiaVisual === true,
            generationRequestId: requestId,
            // Deck copy (headlines/descriptions) is written in the active
            // app language; the server falls back to English per string.
            language: stylist6Language(i18n.language),
          },
        };
        try {
          data = await withRequestDeadline((signal) => invokeStylist6Cloud(cloudBody, {signal}), EDGE_TIMEOUT_MS, cancelSignal);
          // Dev simulator only: disclose fashion-quality RECEIPTS without
          // products, profile data, user IDs, merchant links or credentials.
          // A successful request is not proof that the model formed three
          // independent, photo-judged outfits.
          if (__DEV__ && data?.diagnostics?.modelFashionSelection) {
            const qa = data.diagnostics;
            console.warn('[S6 FASHION QA]', JSON.stringify({
              director: qa.modelFashionSelection,
              review: qa.visualReviewCoverage,
              decisions: (qa.visualQualityDecisions || []).map((decision: any) => ({
                quality: decision.quality, reason: decision.reason,
                scores: decision.scores,
              })),
              displayed: Array.isArray(data.outfits) ? data.outfits.length : 0,
            }));
          }
        } catch (error) {
          // Actual iOS QA: Supabase returned HTTP200/7.8KB for two
          // independently judged outfits, but CFNetwork lost the original
          // long-held response. Read only the SAME settled paid request
          // within a bounded window; NEVER POST another NVIDIA/paid call.
          // A user cancellation or explicit source/quality refusal never
          // triggers result recovery.
          const code=error instanceof OutfitGenerationFailure?error.code:'';
          const transportFailure=error instanceof RequestTimeoutError ||
            (error instanceof OutfitGenerationFailure &&
              (code==='staging_compute_unavailable' ||
               code==='stylist6_ranking_failed'));
          if(transportFailure && !cancelSignal?.aborted && isCurrentGeneration()){
            try{
              const saved=await withRequestDeadline(
                signal=>recoverStylist6CloudResult(requestId,{signal}),
                6500,cancelSignal);
              if(saved){
                data=saved;
                invokeError=null;
                if(__DEV__)console.warn('[S6 RECOVERY QA]',{
                  outcome:'verified_completed_result',
                  looks:saved.outfits.length,
                });
              }else invokeError=error;
            }catch{invokeError=error;}
          }else invokeError=error;
        }
      } else if (s6Active) {
        const s6SourceMode = (currentSource === 'wardrobe'
          ? 'wardrobe'
          : baseItemId ? 'mixed' : 'catalog') as 'wardrobe' | 'catalog' | 'mixed';
        const catalogRows = s6SourceMode === 'wardrobe'
          ? []
          : await loadStylistCatalogInventory(cancelSignal);
        if (!isCurrentGeneration()) return;
        const anchorFallback = !baseItem && baseItemId
          ? useWardrobeStore.getState().items.find((it: any) => String(it?.id) === String(baseItemId))
          : undefined;
        const anchorSource = baseItem || anchorFallback;
        const s6WardrobeItems = s6SourceMode === 'wardrobe'
          ? payloadItems
          : (s6SourceMode === 'mixed' && anchorSource && baseItemId)
            ? [{
                id: baseItemId,
                name: (anchorSource as any).name || (anchorSource as any).type || (anchorSource as any).subCategory || t('common.clothingItem'),
                type: (anchorSource as any).type || (anchorSource as any).subCategory || 'top',
                category: (anchorSource as any).category || (anchorSource as any).type || 'tops',
                color: (anchorSource as any).color || (anchorSource as any).primaryColor || 'neutral',
                brand: (anchorSource as any).brand || '',
                description: (anchorSource as any).description || (anchorSource as any).name || '',
                imageUrl: (anchorSource as any).imageUrl || '',
                macroCategory: preferMappedMacro(
                  (anchorSource as any).macroCategory,
                  getBackendMacroCategory((anchorSource as any).type || (anchorSource as any).subCategory || '', (anchorSource as any).category || '', (anchorSource as any).name || ''),
                ),
                isWardrobe: true,
                isShopItem: false,
              }]
            : undefined;
        const s6Personalization = buildStylist6Personalization();
        const bridgeBody = buildStylist6BridgeBody({
          request: {
            style: styleToUse,
            occasion: occasionToUse || 'Any',
            brief: edgePrompt,
            weather: resolvedWeather?.temp != null
              ? {temp: resolvedWeather.temp, condition: resolvedWeather.condition || 'clear'}
              : undefined,
            budget: shopBudget ? {amount: shopBudget.amount, currency: shopBudget.currency} : undefined,
            ...s6Personalization,
            recentSignatures: history.recentLookSignatures,
            excludeItemIds: stylist6CloudRecentExclusions(history, baseItemId),
            excludeImageUrls: stylist6CloudRecentImageUrls(history, anchorImageGuard),
            excludeProductNames: stylist6CloudRecentProductNames(history, anchorNameGuard),
            requiredIds: baseItemId ? [baseItemId] : undefined,
            sourceMode: s6SourceMode,
            enableVisual: nvidiaVisual === true,
            generationRequestId: requestId,
            language: stylist6Language(i18n.language),
          },
          catalogRows: catalogRows as unknown as Record<string, unknown>[],
          ...(s6WardrobeItems ? { wardrobeItems: s6WardrobeItems as Record<string, unknown>[] } : {}),
        });
        try {
          data = await withRequestDeadline((signal) => invokeStylist6Bridge(bridgeBody, {signal}), EDGE_TIMEOUT_MS, cancelSignal);
        } catch (error) { invokeError = error; }
      } else {
        ({ data, error: invokeError } = await withRequestDeadline((signal) => supabase.functions.invoke('generate-outfits', {
          signal,
          headers: {Authorization: `Bearer ${generationAccessToken}`},
          body: requestBody,
        }), EDGE_TIMEOUT_MS, cancelSignal));
      }

      if (!isCurrentGeneration()) return;
      if (__DEV__) void 0;
      // The dev bridge throws classified Stylist 6 failures; rethrow them
      // intact so their real code reaches the screen. Never translate a
      // Stylist 6 failure through the Stylist 5 code map.
      if (invokeError) {
        if (invokeError instanceof OutfitGenerationFailure) throw invokeError;
        throw await outfitGenerationFailure(data, invokeError);
      }
      // Stylist 6 only returns a partial deck after a valid visual critique
      // admits fewer than three *approved* final looks. Unlike the historical
      // three-or-fail path, show those actual approved looks instead of
      // surfacing an artificial error after the backend has already charged
      // the user's one generation. Never accept an unverified partial deck.
      // Recognize Stylist 6 server responses whether routed via the isolated
      // staging proxy (s6CloudActive) or the production generate-outfits gateway.
      s6CloudActive = s6CloudActive || isStylist6CloudVersion(data?.generationVersion);
      const s6CloudAcceptance = s6CloudActive ? stylist6CloudCompletion(data) : null;
      const s6DevVerifiedPartial = s6Active && data?.success === true && data?.status === 'partial'
        && Array.isArray(data?.outfits) && data.outfits.length >= 1 && data.outfits.length <= 2
        && data?.visualStatus === 'NVIDIA_APPLIED'
        && data?.visualReceipt?.visualApproval === 'verified_partial'
        && data?.visualReceipt?.displayedJudged === data.outfits.length
        && data?.visualReceipt?.displayedLooks === data.outfits.length
        && data.outfits.every((look: any) => look?.fashionDiagnostics?.visualVerdict === 'JUDGED');
      const s6VerifiedPartial = s6CloudAcceptance === 'verified_partial' || s6DevVerifiedPartial;
      if (s6CloudActive && data?.success === true && !s6CloudAcceptance) {
        throw new OutfitGenerationFailure('outfitMaker.noMatchingClothing', 'stylist6_incomplete_cloud_deck', 'stylist6_render');
      }

      // Stylist 6 (cloud or local V3 bridge) fetches and validates CBU FX
      // server-side when a budget is requested. Attach the server-returned
      // validated snapshot to shopBudget so client-side fitsCap checks match
      // without failing cross-currency decks.
      if ((s6CloudActive || s6Active) && shopBudget && data?.success) {
        if (s6CloudActive || data?.currencyConversion?.active === true) {
          shopBudget = applyStylist6CloudBudgetFx(shopBudget, data?.currencyConversion) ?? null;
        }
      }
      if (shopBudget?.fx && !s6CloudActive && !s6Active && data?.success && data?.budgetReference?.id !== shopBudget.fx.snapshot.id) throw new OutfitGenerationFailure('outfitMaker.budgetRatesUnavailable');
      if (data && data.success && data.outfits && data.outfits.length > 0) {
        // Feed the rotation window BEFORE normalizing — the next tap must
        // exclude these exact ids even if the deck is edited downstream.

        const slotDeckUsed = new Set<string>();
        const wrapLook = (outfit: any, items: any[], idx: number): GeneratedOutfit => {
          const copy = stylingCopyParts(items, stylingContext({style:styleToUse,occasion:occasionToUse,request:effectivePrompt||promptText,weather:resolvedWeather}));
          const description = outfitDescription(outfit, items, stylingContext({
            style: styleToUse, occasion: occasionToUse,
            request: effectivePrompt || promptText, weather: resolvedWeather,
          }));
          const judgeOk = /^stylist-[56]-/.test(String(data.generationVersion || '')) || passesStyleJudge(items as any[], styleToUse, `${occasionToUse} ${effectivePrompt || promptText || ''}`, resolvedWeather, baseItemId,useStylePreferenceStore.getState().preferences);
          // Hosted confidence is not a score from this client's occasion judge.
          const baseScore = outfitCoherence(items, stylingContext({style:styleToUse, occasion:occasionToUse, request:effectivePrompt||promptText, weather:resolvedWeather})).score;
          const editorial = extractStylist6EditorialFields(outfit);
          const serverTips = editorial.stylingTips || [];
          // Server v205 sends no localized tips; fall back to the
          // localized, evidence-grounded tips. Restated advice is
          // suppressed below: never render the description as its own tip.
          const resolvedTipsList = distinctStylingTips(
            editorial.stylistNote || description,
            serverTips.length ? serverTips : copy.tips,
          );
          return {
            ...outfit,
            // Truthful per-look provenance: only genuine reviewed looks get 'ai'.
            selectionSource:resolveOutfitSelectionSource(outfit, data),
            generationRequestId:data.generationRequestId || (s6Active ? requestId : undefined),engineVersion:data.generationVersion,
            id: outfit.id || `look_${tapNonce}_${idx}`,
            description,
            stylistNote: editorial.stylistNote,
            whyItFlattersYou: editorial.whyItFlattersYou,
            colorStory: editorial.colorStory,
            silhouetteFormula: editorial.silhouetteFormula,
            stylingTipsList: serverTips.length > 0 ? resolvedTipsList : undefined,
            stylingStyle: styleToUse,
            stylingOccasion: `${occasionToUse} ${effectivePrompt || promptText || ''}`,
            stylingRequest: effectivePrompt || promptText || '',
            serverTips: serverTips.length > 0,
            items,
            mainImage: items[0]?.image || items[0]?.imageUrl || outfit.mainImage || '',
            matchScore: judgeOk ? baseScore : Math.min(baseScore, 0.69),
            stylingTips: resolvedTipsList.join(' '),
            weather: resolvedWeather,
          };
        };
        // The Stylist 6 dev deck is ranked by the bridge over catalog rows, so
        // it flows through the shop pipeline with its exact plan intact: the
        // shared Stylist 5 taste gates (base-shirt-only tops, style-judge
        // repair, closest-match recovery) must not rewrite it. Only the
        // rendering contract is enforced; budgets still apply downstream.
        const pipelineSource = s6Active ? effectiveSource : effectiveSource;
        const s6Acceptance = s6Active ? acceptStylist6DevDeck(data.outfits, (data as any)?.sourceMode) : null;
        // The cloud deck is ranked server-side by the Stylist 6 engine over
        // server inventory. Like the local bridge deck, it flows through the
        // pipeline with its exact plan intact: the shared Stylist 5 taste
        // gates (base-shirt-only repair, style-judge rewrite, closest-match
        // recovery) must not rewrite or replace it. Only the rendering
        // contract is enforced — source-aware, because wardrobe and mixed
        // decks legitimately carry owned pieces — and budgets still apply
        // downstream.
        const s6CloudAcceptance = s6CloudActive
          ? acceptStylist6CloudDeck(data.outfits, (data as any)?.sourceMode)
          : null;
        const prepared = (s6Acceptance || s6CloudAcceptance)
          ? {
            cleaned: (s6Acceptance ?? s6CloudAcceptance)!.accepted,
            accepted: (s6Acceptance ?? s6CloudAcceptance)!.accepted,
            recovered: [] as any[],
            rejections: (s6Acceptance ?? s6CloudAcceptance)!.rejections,
          }
          : prepareStylistResponse(data.outfits, alternativeItems, {
          anchorId: baseItemId, style: styleToUse, occasion: `${occasionToUse} ${effectivePrompt || promptText || ''}`,
          weather: resolvedWeather, source: pipelineSource, accepts: fitsCap,
          preferences: useStylePreferenceStore.getState().preferences,
          recentLookSignatures: history.recentLookSignatures,
          history,
          includeReserve: !data.generationVersion,
          optionalLayer:data.compositionProtocol==='optional-layer-v1',
          immutablePlan: /^stylist-[3456]-/.test(String(data.generationVersion || '')),
        });
        const cleanedOutfits = prepared.cleaned;
        const recovered = prepared.recovered.map((look, index) =>
          wrapLook({id: `recovered_${tapNonce}_${index}`, matchScore: look.quality}, look.items, index));
        const judgedOutfits = [...prepared.accepted.map((look, index) => wrapLook(look, look.items, index)), ...recovered];
        if (__DEV__ && Object.keys(prepared.rejections).length) readinessLogger.debug('[AIOutfitmaker] response validation', [prepared.rejections]);

        let withinBudget = shopBudget
          ? judgedOutfits.filter((outfit: GeneratedOutfit) => fitsCap(outfit.items as any[]))
          : judgedOutfits;
        // Never restore an over-cap or unpriced look after budget validation.
        if (withinBudget.length === 0 && judgedOutfits.length > 0) {
          if (__DEV__ && shopBudget) {
            readinessLogger.debug(String('[AIOutfitmaker] no judged outfits satisfy the verified budget'), [{
              budget: shopBudget,
              spends: judgedOutfits.map((o: GeneratedOutfit) => outfitShopSpend(o.items as any[], liveShopMapped, shopBudget?.currency, shopBudget?.fx)),
            }]);
          }
          withinBudget = [];
        }
        if (__DEV__ && shopBudget) {
          readinessLogger.debug(String('[AIOutfitmaker] budget'), [shopBudget, 'spends', judgedOutfits.map((o: GeneratedOutfit) => outfitShopSpend(o.items as any[], liveShopMapped, shopBudget?.currency, shopBudget?.fx)), 'kept', withinBudget.length]);
        }
        const budgetedOutfits = withinBudget;

        // Diversity gate: no non-anchor product may repeat across looks
        // (same SKU, normalized name, or normalized image). Same archetype
        // and same garment family are allowed when the products differ.
        // Near-duplicate edge looks are replaced from the remaining pool
        // before anything is relaxed. Accepted looks seed slotDeckUsed, so
        // fills rotate every slot. Uniqueness is relaxed only when the
        // inventory genuinely cannot supply enough distinct products.
        // Product identity: id + normalized name + normalized image. Garment
        // family is NOT identity — a black loafer and a brown loafer are two
        // products, not a duplicate.
        const productKeysOf = (x: any): string[] => productIdentityKeys(x);
        const anchorKeys = baseItemId
          ? new Set<string>([
              String(baseItemId),
              String(baseItemId).replace(/^shop_/i, ''),
              ...[...budgetedOutfits.flatMap((o: GeneratedOutfit) => o.items as any[]), ...genPool]
                .filter((x: any) => String(x?.id ?? '').replace(/^shop_/i, '') === String(baseItemId).replace(/^shop_/i, ''))
                .flatMap((x: any) => productKeysOf(x)),
            ])
          : undefined;
        // The anchor pins one slot of the card. That slot is excluded from the
        // VISUAL comparison: repeating the anchor is the user's explicit
        // choice, repeating the rest of the formula is not.
        const anchorSlot = ((): DiversitySlot | null => {
          if (!baseItemId) return null;
          const anchorItem = [...budgetedOutfits.flatMap((o: GeneratedOutfit) => o.items as any[]), ...genPool]
            .find((x: any) => String(x?.id ?? '').replace(/^shop_/i, '') === String(baseItemId).replace(/^shop_/i, ''));
          return anchorItem ? diversitySlotOf(anchorItem) : null;
        })();
        if (__DEV__) readinessLogger.debug(String(`[AIOutfitmaker] fill start: judged=${judgedOutfits.length} budgeted=${budgetedOutfits.length}`), []);
        // The edge's capacity verdict (active / strict / forced-repeat slots)
        // as reported by the authoritative valid pool.
        const edgeDiversityCapacity = ((): { activeSlots?: DiversitySlot[]; strictSlots?: DiversitySlot[]; forcedRepeatSlots?: DiversitySlot[] } | undefined => {
          const raw = (data as any)?.diversity;
          if (!raw || typeof raw !== 'object') return undefined;
          const slots = (value: unknown): DiversitySlot[] | undefined =>
            Array.isArray(value) ? value.filter((slot): slot is DiversitySlot => typeof slot === 'string') : undefined;
          const active = slots(raw.activeSlots);
          const strict = slots(raw.strictSlots);
          const forced = slots(raw.forcedRepeatSlots);
          if (!active && !strict && !forced) return undefined;
          return { activeSlots: active, strictSlots: strict, forcedRepeatSlots: forced };
        })();
        // The client renders 4-slot cards (layer + top + bottom + shoes), so
        // every card slot participates in the composition.
        const clientDiversitySlots: DiversitySlot[] = ['top', 'outerwear', 'bottom', 'shoes'];
        const {
          deck: assembledOutfits,
          relaxed: deckRelaxed,
          relaxReason: deckRelaxReason,
          archetypes: deckArchetypes,
          similarities: deckSimilarities,
          inventory: deckInventory,
        } = s6Active || s6CloudActive || /^stylist-[56]-/.test(String(data.generationVersion || ''))
          ? {deck:budgetedOutfits,relaxed:false,relaxReason:undefined,
             archetypes:[] as string[],similarities:[] as {a:number;b:number;score:number}[],
             inventory:undefined as ReturnType<typeof assembleDiverseDeck<GeneratedOutfit>>['inventory'] | undefined}
          : assembleDiverseDeck<GeneratedOutfit>({
          candidates: budgetedOutfits,
          itemsOf: (o) => o.items as any[],
          qualityOf: (o) => Number(o.matchScore ?? 0.9),
          recencyOf: o => recentLookSimilarity(o.items, history.recentLookSignatures),
          priorityOfDeck: deck => rotation.priority(deck.flatMap(look => look.items)),
          keysOf: productKeysOf,
          anchorKeys,
          anchorSlot,
          // Every card the client renders is a 4-slot look
          // (layer + top + bottom + shoes), so all four slots participate.
          activeSlots: clientDiversitySlots,
          // The user sees three cards.
          target: 3,
          // The edge owns the valid pool and therefore the capacity verdict.
          // Re-deriving it from the truncated client pool would reject the
          // edge's legitimate forced repeat and cost the user cards.
          capacity: recovered.length ? undefined : edgeDiversityCapacity,
          usedKeys: slotDeckUsed,
          // The VALID pool (style / occasion / climate filtered) decides
          // whether the inventory is genuinely thin. A catalogue full of
          // alternatives must never fall back to three colourways of one
          // formula, so relaxation is gated on this assessment.
          poolItems: [...budgetedOutfits.flatMap(look => look.items)],
          debug: __DEV__
            ? (message: string, data?: unknown) => readinessLogger.debug(String(`[stylist-diversity] ${message}`), data ? [data] : [])
            : undefined,
        });
        const finalOutfits = assembledOutfits;
        const deckProducts = analyzeDeckProductDiversity(
          finalOutfits.map((outfit) => outfit.items as any[]),
          { anchorKeys, forcedSlots: edgeDiversityCapacity?.forcedRepeatSlots || deckInventory?.forcedRepeatSlots },
        );
        if (__DEV__) {
          readinessLogger.debug(String('[AIOutfitmaker] stylist deck'), [{
            archetypes: deckArchetypes,
            similarities: deckSimilarities.map((s) => `${s.a + 1}<->${s.b + 1}=${s.score.toFixed(2)}`),
            relaxed: deckRelaxed,
            reason: deckRelaxReason,
            uniqueProductsPerSlot: deckInventory?.uniqueProductsPerSlot,
            maxDistinctProducts: deckInventory?.maxDistinctProducts,
            supportsUniqueProducts: deckInventory?.supportsUniqueProducts,
            nonAnchorProductReuseCount: deckProducts.nonAnchorProductReuseCount,
            illegalProductReuseCount: deckProducts.illegalProductReuseCount,
            forcedRepeatProducts: deckProducts.forcedRepeatProducts,
            anchorRepeatProducts: deckProducts.anchorRepeatProducts,
            repeatedProductKeys: deckProducts.repeatedProductKeys,
            anchorRepetitionCount: deckProducts.anchorRepetitionCount,
          }]);
          const decision = deckProducts.illegalProductReuseCount > 0
            ? 'REPEATED_PRODUCTS'
            : (deckProducts.forcedRepeatProducts.length > 0
              ? 'FORCED_SLOT_REUSE'
              : 'UNIQUE_PRODUCTS');
          readinessLogger.debug(String('[stylist-product-diversity]'), [JSON.stringify({
            decision,
            nonAnchorProductReuseCount: deckProducts.nonAnchorProductReuseCount,
            illegalProductReuseCount: deckProducts.illegalProductReuseCount,
            forcedRepeatProducts: deckProducts.forcedRepeatProducts,
            anchorRepeatProducts: deckProducts.anchorRepeatProducts,
            repeatedProductKeys: deckProducts.repeatedProductKeys,
            repeatedCanonicalKeys: deckProducts.repeatedCanonicalKeys,
            repeatedProducts: deckProducts.repeatedProducts,
            anchorRepetitionCount: deckProducts.anchorRepetitionCount,
            lookProductKeys: deckProducts.lookProductKeys,
            lookCanonicalProducts: finalOutfits.map((outfit) =>
              (outfit.items as any[]).map((item) => canonicalProductKey(item)),
            ),
            looks: finalOutfits.map((outfit) => (outfit.items as any[]).map((item) => String(item?.id ?? ''))),
            relaxReason: deckRelaxReason,
            supportsUniqueProducts: deckInventory?.supportsUniqueProducts,
            activeSlots: deckInventory?.activeSlots,
            strictSlots: deckInventory?.strictSlots,
            forcedRepeatSlots: deckInventory?.forcedRepeatSlots,
            uniqueProductsPerSlot: deckInventory?.uniqueProductsPerSlot,
            deckSize: finalOutfits.length,
            deckTarget: 3,
            hasQualitySignal: true,
            // End-to-end marker: the edge shipped its capacity verdict, so
            // the client did NOT have to re-derive it from a truncated pool.
            edgeCapacity: edgeDiversityCapacity ? {
              activeSlots: edgeDiversityCapacity.activeSlots,
              strictSlots: edgeDiversityCapacity.strictSlots,
              forcedRepeatSlots: edgeDiversityCapacity.forcedRepeatSlots,
            } : null,
          })]);
        }
        if (__DEV__ && deckRelaxed) readinessLogger.debug(String(`[AIOutfitmaker] deck relaxed (${deckRelaxReason}) after strict diverse alternatives were exhausted`), []);
        if (__DEV__) readinessLogger.debug(String(`[AIOutfitmaker] nonce=${generationNonce.current} edge=${cleanedOutfits.length} shown=${finalOutfits.length}`), []);

        if (finalOutfits.length === 0) {
          if (s6Active || s6CloudActive) {
            throw new OutfitGenerationFailure(
              'outfitMaker.noMatchingClothing',
              s6CloudActive ? 'stylist6_client_deck_rejected' : 'stylist6_deck_empty',
              s6CloudActive ? 'stylist6_render' : 'stylist6_dev');
          }
          throw new OutfitGenerationFailure('outfitMaker.noMatchingClothing');
        }

        if (!isCurrentGeneration()) return;
        if (isMounted.current) {
          // Only validated, in-cap looks may become visible.
          const inCap = finalOutfits.filter((o) => fitsCap(o.items as any[]));
          const overCap = finalOutfits.filter((o) => !fitsCap(o.items as any[]));
          const shownOutfits = inCap.slice(0, 3);
          if (shownOutfits.length !== 3 && !(s6VerifiedPartial &&
              shownOutfits.length === data.outfits.length) &&
              !(/^stylist-[56]-/.test(String(data.generationVersion||'')) &&
                data.inventoryReason==='distinct_editorial_inventory_limited' && shownOutfits.length>0)) {
            if (s6CloudActive || s6Active) throw new OutfitGenerationFailure('outfitMaker.noMatchingClothing', 'stylist6_client_deck_rejected', s6CloudActive ? 'stylist6_render' : 'stylist6_dev');
            throw new Error('incomplete_outfit_deck');
          }
          const previousKeys = new Set(history.previousDeckProductKeys);
          const previousShoeKeys = new Set(history.previousShoeProductKeys ?? history.previousDeckProductKeys);
          const previousDeckOverlapBySlot = Object.fromEntries(['outerwear','top','bottom','shoes'].map(slot=>[slot,
            shownOutfits.flatMap(o=>o.items as any[]).filter(item=>item.macroCategory===slot && String(item.id||'').replace(/^shop_/i,'')!==String(baseItemId||'').replace(/^shop_/i,'')
              && productIdentityKeys(item).some(key=>(slot==='shoes'?previousShoeKeys:previousKeys).has(key))).length]));
          // Edge overlap describes its original looks. A locally recomposed
          // quartet has different products and is outside that audit.
          // Repair may adjust labels, but must never reintroduce a product
          // that the authoritative backend deck successfully avoided.
          for (const [slot,count] of Object.entries(previousDeckOverlapBySlot)) {
            // The dev bridge ships its exact deck; rotation-overlap audit
            // applies to recomposed edge decks only.
            if (!s6Active && !s6CloudActive && data.generationVersion && !/^stylist-5-/.test(String(data.generationVersion)) && count > Number(data.previousDeckOverlapBySlot?.[slot] ?? 0)) throw new Error('client_rotation_overlap');
          }

          // Stylist 6 Cloud has already performed the authoritative entitlement
          // check and debited edge:aiOutfits in the server's single admission.
          // Do not run a second client quota-consumption RPC after a paid
          // success: it can reject a valid deck and increments a separate
          // aiOutfits counter. Keep the session/nonce guard for every engine.
          if ((!s6CloudActive && !(await consumeOrPaywall('aiOutfits', {cancelSignal}))) || !isCurrentGeneration()) return;
          setResultBudget(shopBudget);
          // Record the ACTUAL engine that produced this deck for dev display.
          setLastEngineVersion(String(data.generationVersion || 'unknown'));
          setLastEngineDetail(stylist6VisualDiagnostic(data) || (data?.diagnostics?.visualVerdict ? `visual ${String(data.diagnostics.visualVerdict)}` : (s6Active ? 'local bridge' : null)));
          setOutfits(shownOutfits);
          // Honest partial-deck explanation (published with the validated deck).
          const partialNoteText = shownOutfits.length > 0 && shownOutfits.length < 3
            ? (s6VerifiedPartial
                ? t('outfitMaker.visualApprovedPartial', { count: shownOutfits.length })
                : data?.inventoryReason === 'distinct_editorial_inventory_limited'
                  ? t('outfitMaker.distinctInventoryLimited')
                  : null)
            : null;
          setInventoryNote(partialNoteText);
          // History persistence must not turn already rendered success into
          // an error (or charge a use for a screen cleared by a cache failure).
          try { await recordDisplayedDeck(shownOutfits, scope, requestId); }
          catch { console.warn('[AIOutfitmaker] Could not persist displayed outfit history'); }
          if (!isCurrentGeneration()) return;
          recordShownOutfits(shownOutfits, recencyScope);
          if (__DEV__) void 0;
          setLoading(false);
        }
        return;
      }

      if (__DEV__ && data?.debug) readinessLogger.debug(String('[AIOutfitmaker] edge debug:'), [data.debug]);
      const edgeErr: any = await outfitGenerationFailure(data);
      if (data?.debug) edgeErr.debug = data.debug;
      throw edgeErr;
    } catch (err: any) {
      if (fallbackTimer.current) clearTimeout(fallbackTimer.current);
      if (!isCurrentGeneration()) return;
      if (err instanceof OutfitGenerationFailure && err.requiresSubscription) {
        setOutfits([]);
        setLoading(false);
        setError(t(err.translationKey));
        navigation.navigate('Paywall');
        return;
      }
      const noMatch = err instanceof OutfitGenerationFailure
        ? ['outfitMaker.noMatchingClothing', 'outfitMaker.aiUnavailable'].includes(err.translationKey)
        : ['No complete outfits returned from AI', 'incomplete_outfit_deck', 'client_rotation_overlap'].includes(err?.message);
      // Server failure stays visible. Do not silently replace a failed new
      // generation with local/previous suggestions labeled as generated.
      const failure = err instanceof RequestTimeoutError
        ? new OutfitGenerationFailure('outfitMaker.requestTimeout', 'request_timeout', 'transport')
        : noMatch && !(err instanceof OutfitGenerationFailure)
        ? new OutfitGenerationFailure('outfitMaker.noMatchingClothing') : err;
      const messageKey = noMatch && occasionToUse === 'formal' ? 'outfitMaker.formalInventoryShortfall'
        : failure instanceof OutfitGenerationFailure ? failure.translationKey : 'outfitMaker.generateFailed';
      console.warn('[AIOutfitmaker] No outfit available', { source: effectiveSource, messageKey: failure instanceof OutfitGenerationFailure ? failure.translationKey : 'outfitMaker.generateFailed' });
      if (isMounted.current) {
        setOutfits([]);
        setLoading(false);
        setLastFailureCode(failure instanceof OutfitGenerationFailure
          ? String(failure.code || failure.translationKey || failure.message || 'unknown')
          : String((failure as Error)?.message || 'unknown'));
        setError(t(messageKey, {
          defaultValue: 'Could not create an outfit right now. Please try again.',
        }));
      }
    }
  };

  if (makerPhase === 'results') {
    const resultsStyleLabel = getAiStyleLabel(outfits[0]?.stylingStyle || selectedStyle, t);
    const resultsOccasionLabel = selectedOccasion ? getOccasionLabel(selectedOccasion, t) : undefined;
    const resultsSourceLabel = currentSource === 'shop'
      ? t('outfitMaker.newClothing', { defaultValue: 'New clothing' })
      : t('outfitMaker.fromWardrobe', { defaultValue: 'From wardrobe' });
    const resultsTemp = outfits.find((look) => look.weather?.temp != null)?.weather?.temp;
    const resultsContextLine = [
      resultsStyleLabel,
      resultsOccasionLabel,
      resultsSourceLabel,
      resultsTemp != null ? `${resultsTemp}°C` : undefined,
      t('outfitMaker.looksCount', { count: outfits.length, defaultValue: '{{count}} looks' }),
    ].filter(Boolean).join(' · ');
    const quickDates = [
      { offset: 0, label: t('outfitMaker.today', 'Today') },
      { offset: 1, label: t('outfitMaker.tomorrow', 'Tomorrow') },
      { offset: 2, label: t('outfitMaker.inTwoDays', 'In 2 days') },
    ].map((entry) => {
      const date = new Date();
      date.setHours(12, 0, 0, 0);
      date.setDate(date.getDate() + entry.offset);
      return { ...entry, date, active: localDateKey(date) === localDateKey(calendarDate) };
    });
    const modalBottomPad = Math.max(insets.bottom, 12) + 16;

    const renderLookCard = (outfit: GeneratedOutfit, index: number) => {
      const isStylist6Look = isStylist6CloudVersion(outfit.engineVersion)
        || isStylist6DevVersion(outfit.engineVersion);
      // NOTE FOR AI AGENTS: Clothing swap UI is hidden for now (ENABLE_LOOK_ITEM_SWAP_UI = false).
      const canSwapLook = ENABLE_LOOK_ITEM_SWAP_UI && isStylist6Look && (
        isStylist6DevVersion(outfit.engineVersion)
          ? STYLIST6_DEV_ENABLED
          : STYLIST6_CLOUD_ENABLED
      );
      const activeSwapSlot = swappingSlotKey?.startsWith(`${outfit.id}:`)
        ? swappingSlotKey.slice(outfit.id.length + 1)
        : null;
      const undoEntry = swapUndoMap[outfit.id];
      const swapError = swapErrorByLook[outfit.id];
      const budgetWarn = swapBudgetWarnByLook[outfit.id];

      const total = outfitTotalDisplay(outfit.items as any[], liveShopMapped, displayRates, resultBudget);
      const mixedSubtotals = !total && mixedCurrencyPriced(outfit.items as any[], liveShopMapped)
        ? outfitCurrencySubtotals(outfit.items as any[], liveShopMapped)
        : [];
      const priceText = total
        ? total.label
        : mixedSubtotals.length >= 2
          ? mixedSubtotals.map(({ currency, price }) => formatMoney(price, currency)).join(' + ')
          : null;
      const showReferenceRate = Boolean(total?.converted && total.referenceDate);
      const showAvailabilityHint = hasAnyOfferCaveat(outfit.items as any[]);
      const showFeedback = canRecordLookFeedback(outfit);

      const feedbackKey = `${outfit.generationRequestId}:${outfit.id}`;
      const activeRating = lookRatings[feedbackKey];
      const selectedTags = lookFeedbackTags[feedbackKey] || [];
      const feedbackBusy = Boolean(feedbackPendingKeys[feedbackKey]);
      const feedbackChips = activeRating === -1
        ? filterDislikeFeedbackChips(DISLIKE_FEEDBACK_CHIPS, outfit.items as any[])
        : activeRating === 1
          ? LIKE_FEEDBACK_CHIPS
          : [];
      const shoesItem = (outfit.items as OutfitItem[]).find((item) =>
        canonicalizeMacroCategory(item.macroCategory || item.type || '') === 'shoes');
      const shoesLocked = Boolean(shoesItem && baseItemId && String(shoesItem.id) === String(baseItemId));
      const showSwapShoesCta = Boolean(
        canSwapLook && shoesItem && !shoesLocked && selectedTags.includes('wrong_shoes'));

      const comboKey = outfitComboKey(outfit.items);
      const isSaved = savedComboKeys.has(comboKey);
      const isSaving = savingLookKey === comboKey;
      let calendarComboKey = '';
      try {
        calendarComboKey = outfitComboKey(
          stylistCalendarItems(outfit.items, outfit.compositionProtocol) as any[]);
      } catch {
        calendarComboKey = '';
      }
      const plannedDateKey = calendarComboKey ? plannedDateByCombo[calendarComboKey] : undefined;
      const plannedDate = plannedDateKey ? parseCalendarDate(plannedDateKey) : undefined;

      const directionId = outfit.direction?.id;
      const directionSubtitle = directionId
        ? t(`outfitMaker.direction_${directionId}`, { defaultValue: '' })
        : '';
      const noteTips = Array.isArray(outfit.stylingTipsList) && outfit.stylingTipsList.length > 0
        ? outfit.stylingTipsList
        : outfit.stylingTips ? [outfit.stylingTips] : undefined;

      return (
        <View key={outfit.id} testID={`stylistResult-${index}`} style={styles.lookCard}>
          <View style={styles.lookCardHeader}>
            <View style={styles.lookTitleGroup}>
              <View style={styles.lookIndexBadge}>
                <ScaledText style={styles.lookIndexBadgeText}>
                  {String(index + 1).padStart(2, '0')}
                </ScaledText>
              </View>
              <View style={styles.lookTitleCol}>
                <ScaledText style={styles.lookConceptTitle} numberOfLines={1}>
                  {outfit.concept
                    ? outfitConceptDisplayTitle(outfit.concept.id, outfit.concept.title, outfit.engineVersion)
                    : t('outfitMaker.lookNumber', { number: index + 1, defaultValue: 'Look {{number}}' })}
                </ScaledText>
              </View>
            </View>
            {outfit.weather ? (
              <View style={styles.weatherChip}>
                <Ionicons name="cloud-outline" size={13} color={D.textSecondary} />
                <ScaledText style={styles.weatherChipText}>{outfit.weather.temp}°C</ScaledText>
              </View>
            ) : null}
          </View>

          <OutfitSlotGrid
            items={outfit.items}
            weather={outfit.weather}
            priceCatalog={liveShopMapped}
            showBuyButtons={currentSource === 'shop'}
            canSwapItems={canSwapLook}
            lockedItemId={baseItemId}
            swappingSlot={activeSwapSlot}
            onSwapSlot={canSwapLook
              ? (slot, item) => void handleSlotSwap(outfit, index, slot, item)
              : undefined}
            onInspectItem={(payload) => setInspectedItem({ ...payload, outfitId: outfit.id })}
          />
          {undoEntry ? (
            <View testID={`stylistSwapUndoBanner-${index}`} style={styles.swapStatusBanner}>
              <Ionicons name="checkmark-circle-outline" size={15} color={D.accent} />
              <ScaledText style={styles.swapStatusText} numberOfLines={2}>
                {t('outfitMaker.swappedPiece', {
                  defaultValue: 'Swapped {{slot}}',
                  slot: localizedSlotLabel(undoEntry.swappedSlot, t),
                })}
              </ScaledText>
              <TouchableOpacity
                testID={`stylistSwapUndo-${index}`}
                accessibilityRole="button"
                onPress={() => handleUndoSlotSwap(outfit.id)}
                style={styles.swapUndoBtn}
              >
                <ScaledText style={styles.swapUndoBtnText}>
                  {t('common.undo', { defaultValue: 'Undo' })}
                </ScaledText>
              </TouchableOpacity>
            </View>
          ) : null}
          {budgetWarn ? (
            <View testID={`stylistSwapBudgetWarn-${index}`} style={styles.swapBudgetBanner}>
              <Ionicons name="warning-outline" size={15} color="#B45309" />
              <ScaledText style={styles.swapBudgetText} numberOfLines={3}>
                {t('outfitMaker.swapOverBudgetNote', {
                  defaultValue: 'After swapping, this look exceeds your {{cap}} budget.',
                  cap: budgetWarn.cap,
                })}
              </ScaledText>
              {undoEntry ? (
                <TouchableOpacity
                  accessibilityRole="button"
                  onPress={() => handleUndoSlotSwap(outfit.id)}
                  style={styles.swapUndoBtn}
                >
                  <ScaledText style={styles.swapUndoBtnText}>
                    {t('common.undo', { defaultValue: 'Undo' })}
                  </ScaledText>
                </TouchableOpacity>
              ) : null}
            </View>
          ) : null}
          {swapError ? (
            <View testID={`stylistSwapError-${index}`} style={styles.swapErrorBanner}>
              <Ionicons name="alert-circle-outline" size={14} color="#B91C1C" />
              <ScaledText style={styles.swapErrorText}>{swapError}</ScaledText>
              <TouchableOpacity
                accessibilityRole="button"
                accessibilityLabel={t('outfitMaker.dismiss', 'Dismiss')}
                hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
                onPress={() => setSwapErrorByLook((prev) => {
                  const next = { ...prev };
                  delete next[outfit.id];
                  return next;
                })}
              >
                <Ionicons name="close" size={15} color="#991B1B" />
              </TouchableOpacity>
            </View>
          ) : null}

          <OutfitStylistNotes
            testID={`stylistNotes-${index}`}
            summary={outfit.stylistNote || outfit.description}
            whyItFlattersYou={outfit.whyItFlattersYou}
            colorStory={outfit.colorStory}
            silhouetteFormula={outfit.silhouetteFormula}
            tips={noteTips}
            expanded={Boolean(expandedNoteIds[outfit.id])}
            onToggle={() => setExpandedNoteIds((prev) => ({ ...prev, [outfit.id]: !prev[outfit.id] }))}
          />

          {priceText || showFeedback ? (
            <View style={styles.cardMetaSection}>
              <View style={styles.cardMetaRow}>
                <View style={styles.cardTotalCol}>
                  {priceText ? (
                    <>
                      <ScaledText style={styles.priceRowValue} minScale={0.75} numberOfLines={1}>
                        {priceText}
                      </ScaledText>
                      {showAvailabilityHint ? (
                        <ScaledText style={styles.priceFootnote} numberOfLines={1} minScale={0.8}>
                          {t('outfitMaker.storeAvailabilityHint', 'Check final price & size at store')}
                        </ScaledText>
                      ) : null}
                    </>
                  ) : null}
                </View>
                {showFeedback ? (
                  <View testID={`stylistTasteFeedback-${index}`} style={styles.feedbackThumbGroup}>
                    {activeRating ? (
                      <Ionicons name="checkmark-circle" size={16} color="#059669" />
                    ) : null}
                    {([1, -1] as const).map((rating) => {
                      const isSelected = activeRating === rating;
                      return (
                        <TouchableOpacity
                          key={rating}
                          testID={`stylistTaste-${rating === 1 ? 'like' : 'dislike'}-${index}`}
                          accessibilityRole="button"
                          accessibilityLabel={t(rating === 1 ? 'outfitMaker.feedbackLike' : 'outfitMaker.feedbackDislike')}
                          accessibilityState={{
                            selected: isSelected,
                            disabled: feedbackBusy,
                          }}
                          disabled={feedbackBusy}
                          onPress={() => void submitLookFeedback(outfit, rating)}
                          style={[
                            styles.feedbackThumbBtn,
                            isSelected && (rating === 1 ? styles.feedbackThumbLikeActive : styles.feedbackThumbDislikeActive),
                            feedbackBusy ? { opacity: 0.5 } : null,
                          ]}
                        >
                          <Ionicons
                            name={
                              rating === 1
                                ? (isSelected ? 'thumbs-up' : 'thumbs-up-outline')
                                : (isSelected ? 'thumbs-down' : 'thumbs-down-outline')
                            }
                            size={18}
                            color={
                              isSelected
                                ? (rating === 1 ? '#059669' : '#0A1931')
                                : D.textSecondary
                            }
                          />
                        </TouchableOpacity>
                      );
                    })}
                  </View>
                ) : null}
              </View>
              {showFeedback && feedbackChips.length > 0 ? (
                <View testID={`stylistFeedbackChips-${index}`} style={styles.feedbackChipsRow}>
                  {feedbackChips.map((chip) => {
                    const selected = selectedTags.includes(chip.id);
                    return (
                      <TouchableOpacity
                        key={chip.id}
                        testID={`stylistFeedbackChip-${chip.id}-${index}`}
                        accessibilityRole="button"
                        accessibilityState={{ selected, disabled: feedbackBusy }}
                        disabled={feedbackBusy}
                        activeOpacity={0.75}
                        onPress={() => void toggleLookFeedbackChip(outfit, activeRating, chip)}
                        style={[
                          styles.feedbackChip,
                          selected ? styles.feedbackChipSelected : null,
                        ]}
                      >
                        <ScaledText
                          style={[
                            styles.feedbackChipText,
                            selected ? styles.feedbackChipTextSelected : null,
                          ]}
                        >
                          {t(chip.labelKey, { defaultValue: chip.defaultLabel })}
                        </ScaledText>
                      </TouchableOpacity>
                    );
                  })}
                </View>
              ) : null}
              {showSwapShoesCta && shoesItem ? (
                <TouchableOpacity
                  testID={`stylistSwapShoesCta-${index}`}
                  accessibilityRole="button"
                  activeOpacity={0.8}
                  disabled={Boolean(swappingSlotKey)}
                  onPress={() => void handleSlotSwap(outfit, index, 'shoes', shoesItem)}
                  style={[styles.swapShoesCta, swappingSlotKey ? { opacity: 0.55 } : null]}
                >
                  <Ionicons name="swap-horizontal-outline" size={15} color="#FFFFFF" />
                  <ScaledText style={styles.swapShoesCtaText} numberOfLines={1} minScale={0.8}>
                    {t('outfitMaker.swapWrongShoesCta', 'Swap shoes')}
                  </ScaledText>
                </TouchableOpacity>
              ) : null}
            </View>
          ) : null}

          <TouchableOpacity
            testID={`stylistMannequinTryOn-${index}`}
            activeOpacity={0.85}
            style={styles.mannequinTryOnAction}
            accessibilityRole="button"
            onPress={() => {
              const macroToSlot = {
                outerwear: 'layer',
                top: 'top',
                bottom: 'bottom',
                shoes: 'shoes',
                dress: 'dress',
                accessory: 'accessory',
              } as const;
              navigation.navigate('MannequinTryOn', {
                initialItems: outfit.items.map((item, idx) => {
                  const rawMacro = String(item.macroCategory || item.type || '').trim().toLowerCase();
                  const macro =
                    rawMacro === 'accessory' || rawMacro === 'dress'
                      ? rawMacro
                      : canonicalizeMacroCategory(item.macroCategory || item.type || '');
                  const slot = macroToSlot[macro as keyof typeof macroToSlot];
                  const imageUrl =
                    typeof (item as any).imageUrl === 'string' && (item as any).imageUrl
                      ? (item as any).imageUrl
                      : typeof item.image === 'string'
                        ? item.image
                        : undefined;
                  return {
                    id: item.id ? String(item.id) : `stylist-${index}-${idx}`,
                    name: item.name,
                    brand: item.brand,
                    category: item.category,
                    macroCategory: item.macroCategory,
                    type: item.type,
                    image: item.image,
                    imageUrl,
                    ...(slot ? { slot } : {}),
                  };
                }),
                sourceScreen: 'AIOutfit',
              });
            }}
          >
            <Ionicons name="body-outline" size={18} color="#FFFFFF" />
            <ScaledText style={styles.mannequinTryOnActionText} minScale={0.7}>
              {t('outfitMaker.tryOnMannequin', { defaultValue: 'Try on mannequin' })}
            </ScaledText>
          </TouchableOpacity>

          <View style={styles.actionRow}>
            <TouchableOpacity
              testID={`stylistCalendar-${index}`}
              activeOpacity={0.85}
              style={[styles.primaryAction, plannedDate ? styles.primaryActionPlanned : null]}
              onPress={() => openCalendarForOutfit(outfit)}
              accessibilityRole="button"
              accessibilityLabel={plannedDate
                ? `${t('outfitMaker.plannedShort', 'Planned')} ${formatLocalizedPlanningDate(plannedDate, i18n.language)}`
                : planningDate
                  ? t('outfitMaker.planForDate', {
                      defaultValue: 'Plan for {{date}}',
                      date: formatLocalizedPlanningDate(planningDate, i18n.language),
                    })
                  : t('outfitMaker.addToCalendar')}
            >
              <Ionicons
                name={plannedDate ? 'checkmark-circle' : 'calendar-outline'}
                size={16}
                color={plannedDate ? '#047857' : '#102A40'}
              />
              <ScaledText
                style={[styles.primaryActionText, plannedDate ? styles.primaryActionTextPlanned : null]}
                numberOfLines={1}
                minScale={0.7}
              >
                {plannedDate
                  ? t('outfitMaker.plannedShort', 'Planned')
                  : t('outfitMaker.calendarShort', 'Calendar')}
              </ScaledText>
            </TouchableOpacity>

            <TouchableOpacity
              testID={`stylistSave-${index}`}
              activeOpacity={0.85}
              disabled={isSaving}
              style={[styles.secondaryAction, isSaved ? styles.secondaryActionSaved : null, isSaving ? { opacity: 0.6 } : null]}
              onPress={() => handleSaveOutfitPress(outfit)}
              accessibilityRole="button"
              accessibilityState={{ selected: isSaved, disabled: isSaving }}
              accessibilityLabel={planningDate
                ? t('outfitMaker.saveAndConnectTrip', { defaultValue: 'Save + Connect to trip' })
                : t('outfitMaker.saveOutfit')}
            >
              <Ionicons
                name={isSaved ? 'bookmark' : 'bookmark-outline'}
                size={16}
                color={isSaved ? '#122F45' : '#102A40'}
              />
              <ScaledText
                style={[styles.secondaryActionText, isSaved ? styles.secondaryActionTextSaved : null]}
                numberOfLines={1}
                minScale={0.7}
              >
                {isSaved
                  ? t('outfitMaker.savedShort', 'Saved')
                  : t('outfitMaker.saveShort', 'Save')}
              </ScaledText>
            </TouchableOpacity>
          </View>
        </View>
      );
    };

    const inspected = inspectedItem;
    const inspectedOutfit = inspected ? outfits.find((look) => look.id === inspected.outfitId) : undefined;

    return (
      <View style={styles.container}>
        <LinearGradient colors={D.heroGradient} style={StyleSheet.absoluteFill} />
        <View style={[styles.orbTop, { backgroundColor: 'rgba(43,92,233,0.06)', top: insets.top + 40 }]} />
        <View style={[styles.orbBottom, { backgroundColor: 'rgba(236,72,153,0.05)' }]} />

        <SafeAreaView style={{ flex: 1 }} edges={['top', 'left', 'right']}>
          <View style={[styles.header, styles.resultsHeader]}>
            <TouchableOpacity
              onPress={() => { setOutfits([]); setDevDiagExpanded(false); }}
              style={styles.backButton}
              testID="aiResultsBack"
              accessibilityLabel={t('common.back')}
              accessibilityRole="button"
            >
              <Ionicons name="chevron-back" size={22} color="#0A1931" />
            </TouchableOpacity>
            <ScaledText style={styles.headerTitle}>{t('outfitMaker.yourOutfits')}</ScaledText>
            <View style={styles.headerRight} />
          </View>

          {planningDate && (
            <View style={{ paddingHorizontal: 16, paddingBottom: 6 }}>
              <View style={styles.planningBanner}>
                <View style={styles.planningIconWrap}>
                  <Ionicons name="calendar-outline" size={20} color="#173A65" />
                </View>
                <View style={{ flex: 1 }}>
                  <ScaledText style={styles.planningTitle} minScale={0.65}>
                    {t('outfitMaker.planningFor', {
                      defaultValue: 'Planning for {{date}}',
                      date: formatLocalizedPlanningDate(planningDate, i18n.language),
                    })}
                  </ScaledText>
                  <ScaledText style={styles.planningSubtitle} minScale={0.65}>
                    {t('outfitMaker.planningSubtitle', {
                      defaultValue: 'Generated looks will be saved back to this day',
                    })}
                  </ScaledText>
                </View>
              </View>
            </View>
          )}

          {resultBudget && (
            <View testID="aiResultsContext" style={styles.contextStrip}>
              <View testID="activeBudgetStatus" style={styles.budgetPillWrap}>
                <View
                  style={styles.budgetPill}
                  accessibilityLabel={t('outfitMaker.activeBudget', {
                    defaultValue: 'Active budget: {{amount}}. Every shown look is checked against this cap.',
                    amount: formatMoney(resultBudget.amount, resultBudget.currency),
                  })}
                >
                  <Ionicons name="wallet-outline" size={13} color={D.accent} />
                  <ScaledText style={styles.budgetPillText} numberOfLines={1}>
                    {formatMoney(resultBudget.amount, resultBudget.currency)}
                  </ScaledText>
                </View>
              </View>
            </View>
          )}

          <ScrollView
            testID="stylistResultsScroll"
            showsVerticalScrollIndicator={false}
            contentContainerStyle={{
              paddingHorizontal: 16,
              paddingTop: 6,
              paddingBottom: Math.max(insets.bottom + 28, 40),
              gap: 18,
            }}
          >
            {outfits.length < 3 && inventoryNote ? (
              <View testID="stylistPartialDeckNote" style={styles.partialBanner}>
                <Ionicons name="information-circle-outline" size={16} color="#92400E" />
                <ScaledText style={styles.partialBannerText}>{inventoryNote}</ScaledText>
              </View>
            ) : null}
            {outfits.map((outfit, index) => renderLookCard(outfit, index))}

            <View style={styles.resultsFooter}>
              <TouchableOpacity
                testID="aiResultsNewLooks"
                accessibilityRole="button"
                activeOpacity={0.85}
                style={styles.footerPrimary}
                onPress={() => void handleGeneratePress()}
              >
                <Ionicons name="sparkles-outline" size={16} color="#FFFFFF" />
                <ScaledText style={styles.footerPrimaryText} numberOfLines={1} minScale={0.7}>
                  {t('outfitMaker.generateNewLooks', 'New looks')}
                </ScaledText>
              </TouchableOpacity>
              <TouchableOpacity
                testID="aiResultsEditFilters"
                accessibilityRole="button"
                activeOpacity={0.85}
                style={styles.footerSecondary}
                onPress={() => { setOutfits([]); setDevDiagExpanded(false); }}
              >
                <Ionicons name="options-outline" size={16} color="#0A1931" />
                <ScaledText style={styles.footerSecondaryText} numberOfLines={1} minScale={0.7}>
                  {t('outfitMaker.adjustPreferences', 'Edit filters')}
                </ScaledText>
              </TouchableOpacity>
            </View>
            {__DEV__ && process.env.EXPO_PUBLIC_STYLIST_DIAGNOSTICS === 'true' ? (() => {
              const compactEngineLabel = lastEngineVersion
                ? (isStylist6DevVersion(lastEngineVersion)
                  ? 'S6 Local'
                  : isStylist6CloudVersion(lastEngineVersion)
                    ? 'S6 Cloud'
                    : /^stylist-6/i.test(lastEngineVersion)
                      ? 'S6'
                      : /^stylist-5/i.test(lastEngineVersion)
                        ? 'S5'
                        : 'Stylist')
                : 'Dev';
              const compactVisualTag = lastEngineDetail?.startsWith('NVIDIA_APPLIED')
                ? 'Visual OK'
                : lastEngineDetail?.startsWith('NVIDIA_ABSTAINED')
                  ? 'Visual Abstained'
                  : lastEngineDetail?.startsWith('NVIDIA_NOT_RUN')
                    ? 'Text'
                    : lastEngineDetail?.startsWith('NVIDIA_')
                      ? 'Visual'
                      : null;
              return (
                <View style={styles.devPillWrap}>
                  <TouchableOpacity
                    testID="stylistDevPill"
                    activeOpacity={0.75}
                    onPress={() => setDevDiagExpanded((v) => !v)}
                    style={styles.devPill}
                    accessibilityRole="button"
                    accessibilityState={{ expanded: devDiagExpanded }}
                  >
                    <View style={[
                      styles.devPillDot,
                      compactVisualTag === 'Visual OK' ? styles.devPillDotOk : null,
                    ]} />
                    <ScaledText
                      testID="stylistEngineBanner"
                      numberOfLines={1}
                      ellipsizeMode="tail"
                      style={styles.devPillText}
                    >
                      {`${compactEngineLabel} · ${outfits.length} looks${compactVisualTag ? ` · ${compactVisualTag}` : ''}`}
                    </ScaledText>
                    <Ionicons
                      name={devDiagExpanded ? 'chevron-up' : 'chevron-down'}
                      size={12}
                      color="#64748B"
                    />
                  </TouchableOpacity>
                  {devDiagExpanded ? (
                    <View testID="stylistDevPillDetails" style={styles.devPillDetails}>
                      <StylistRuntimeDiagnostic engine={lastEngineVersion || undefined} detail={lastEngineDetail || undefined} />
                    </View>
                  ) : null}
                </View>
              );
            })() : null}
          </ScrollView>
        </SafeAreaView>

        <Modal animationType="slide" transparent visible={calendarVisible} onRequestClose={() => setCalendarVisible(false)}>
          <View style={styles.modalOverlay}>
            <Pressable
              style={StyleSheet.absoluteFill}
              onPress={() => setCalendarVisible(false)}
              accessibilityRole="button"
              accessibilityLabel={t('common.cancel')}
            >
              <BlurView intensity={Platform.OS === 'ios' ? 60 : 100} tint="light" style={StyleSheet.absoluteFill} />
            </Pressable>
            <View style={[styles.modalCard, { paddingBottom: modalBottomPad }]}>
              <View style={styles.modalHandle} />
              <ScaledText style={styles.modalTitle} minScale={0.65}>{t('outfitMaker.saveToCalendar')}</ScaledText>
              <ScaledText style={styles.modalSubtitle} minScale={0.65}>{t('outfitMaker.pickDate')}</ScaledText>
              <View style={styles.quickDateRow}>
                {quickDates.map((entry) => (
                  <TouchableOpacity
                    key={entry.offset}
                    testID={`calendarQuickDate-${entry.offset}`}
                    activeOpacity={0.8}
                    onPress={() => setCalendarDate(entry.date)}
                    style={[styles.quickDatePill, entry.active ? styles.quickDatePillActive : null]}
                    accessibilityRole="button"
                    accessibilityState={{ selected: entry.active }}
                  >
                    <ScaledText
                      style={[styles.quickDatePillText, entry.active ? styles.quickDatePillTextActive : null]}
                      numberOfLines={1}
                      minScale={0.75}
                    >
                      {entry.label}
                    </ScaledText>
                  </TouchableOpacity>
                ))}
              </View>
              <View style={styles.datePickerRow}>
                <TouchableOpacity onPress={() => setCalendarDate(current => shiftCalendarDay(current, -1))}>
                  <Ionicons name="chevron-back" size={24} color={D.textPrimary} />
                </TouchableOpacity>
                <ScaledText style={styles.datePickerValue} minScale={0.6}>{formatLocalizedPlanningDate(calendarDate, i18n.language)}</ScaledText>
                <TouchableOpacity onPress={() => setCalendarDate(current => shiftCalendarDay(current, 1))}>
                  <Ionicons name="chevron-forward" size={24} color={D.textPrimary} />
                </TouchableOpacity>
              </View>
              <View style={styles.modalActions}>
                <TouchableOpacity style={styles.modalCancel} onPress={() => setCalendarVisible(false)}>
                  <ScaledText style={styles.modalCancelText} minScale={0.65}>{t('common.cancel')}</ScaledText>
                </TouchableOpacity>
                <TouchableOpacity
                  style={styles.modalConfirm}
                  onPress={() => calendarOutfit && addToCalendar(calendarOutfit, calendarDate)}
                >
                  <LinearGradient colors={[D.accent, '#5B7CF9']} style={StyleSheet.absoluteFill} start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }} />
                  <ScaledText style={styles.modalConfirmText} minScale={0.65}>{t('common.save')}</ScaledText>
                </TouchableOpacity>
              </View>
            </View>
          </View>
        </Modal>

        {/* Collection Category Picker Modal */}
        <Modal animationType="slide" transparent visible={collectionPickerVisible} onRequestClose={() => setCollectionPickerVisible(false)}>
          <View style={styles.modalOverlay}>
            <Pressable
              style={StyleSheet.absoluteFill}
              onPress={() => setCollectionPickerVisible(false)}
              accessibilityRole="button"
              accessibilityLabel={t('common.cancel')}
            >
              <BlurView intensity={Platform.OS === 'ios' ? 60 : 100} tint="light" style={StyleSheet.absoluteFill} />
            </Pressable>
            <View style={[styles.modalCard, { paddingBottom: modalBottomPad }]}>
              <View style={styles.modalHandle} />
              <ScaledText style={styles.modalTitle} minScale={0.65}>{t('outfitMaker.chooseCollection')}</ScaledText>
              <ScaledText style={styles.modalSubtitle} minScale={0.65}>{t('outfitMaker.collectionSubtitle')}</ScaledText>
              <View style={styles.collectionGrid}>
                {COLLECTION_CATEGORIES.map((cat) => {
                  const suggested = cat.id === selectedOccasion;
                  return (
                    <TouchableOpacity
                      key={cat.id}
                      testID={`collectionOption-${cat.id}`}
                      style={[styles.collectionOption, suggested ? styles.collectionOptionSuggested : null]}
                      onPress={() => void handleCollectionSelect(cat.id)}
                      activeOpacity={0.7}
                      accessibilityRole="button"
                      accessibilityState={{ selected: suggested }}
                    >
                      <LinearGradient
                        colors={[D.accent + (suggested ? '33' : '20'), D.accent + (suggested ? '1A' : '10')]}
                        style={StyleSheet.absoluteFill}
                        start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }}
                      />
                      {suggested ? (
                        <View style={styles.collectionSuggestedMark}>
                          <Ionicons name="checkmark-circle" size={15} color={D.accent} />
                        </View>
                      ) : null}
                      <Ionicons name={cat.icon as any} size={24} color={D.accent} />
                      <ScaledText style={styles.collectionOptionText}>{cat.label}</ScaledText>
                    </TouchableOpacity>
                  );
                })}
              </View>
              <TouchableOpacity style={styles.modalCancel} onPress={() => setCollectionPickerVisible(false)}>
                <ScaledText style={styles.modalCancelText}>{t('common.cancel')}</ScaledText>
              </TouchableOpacity>
            </View>
          </View>
        </Modal>

        <OutfitItemDetailModal
          visible={Boolean(inspected)}
          item={inspected?.item ?? null}
          slotLabel={inspected?.slotLabel ?? ''}
          price={inspected?.price}
          priceCurrency={inspected?.priceCurrency}
          displayRates={displayRates}
          buyUrl={inspected?.buyUrl}
          showBuyButton={Boolean(inspected?.showBuyButton)}
          buyLabel={inspected?.buyLabel ?? t('outfitMaker.buy', 'Buy')}
          isLocked={inspected?.isLocked}
          canSwap={Boolean(inspected?.canSwap)}
          isSwapping={Boolean(inspected && swappingSlotKey === `${inspected.outfitId}:${inspected.swapSlot}`)}
          onClose={() => setInspectedItem(null)}
          onBuy={(url) => void openStoreUrl(url)}
          onSwap={inspected && inspectedOutfit && inspected.swapSlot
            ? () => void handleSlotSwap(
                inspectedOutfit,
                outfits.indexOf(inspectedOutfit),
                inspected.swapSlot as Stylist6SwapSlot,
                inspected.item,
              )
            : undefined}
        />
      </View>
    );
  }

  // ── AI thinking view (same page, after setup animates out) ──────────
  // Shows the 3 distinct AI thinking processes grounded in live inputs.
  if (makerPhase === 'thinking') {
    const selectedStyleLabel = getAiStyleLabel(selectedStyle, t);
    const occasionLabel = selectedOccasion ? getOccasionLabel(selectedOccasion, t) : undefined;
    const sourceLabel = currentSource === 'shop'
      ? t('outfitMaker.newClothing', { defaultValue: 'New clothing' })
      : t('outfitMaker.fromWardrobe', { defaultValue: 'From wardrobe' });
    const thinkingSourceMode = (
      currentSource === 'wardrobe'
        ? 'wardrobe'
        : baseItemId ? 'mixed' : 'catalog'
    ) as 'wardrobe' | 'catalog' | 'mixed';
    const thinkingWeather = resolveStylistWeather(userPrompt, weather);
    const thinkingBudgetLabel = (() => {
      // Omit shop budget chip in pure wardrobe mode without mixed/catalog spending.
      if (thinkingSourceMode === 'wardrobe') return undefined;
      try {
        const controlBudget = parseBudgetControl(budgetAmount, budgetCurrency);
        const textBudget = parseBudgetFromText(userPrompt);
        const resolved = controlBudget || textBudget;
        return resolved ? formatMoney(resolved.amount, resolved.currency) : undefined;
      } catch {
        return undefined;
      }
    })();

    const thinkingPoolCount = currentSource === 'shop'
      ? (totalCatalogCount ?? liveShopMapped.length)
      : wardrobeItems.length;
    const thinkingPoolHasMore = currentSource === 'shop'
      ? (!totalCatalogCount && shopCatalogHasMore)
      : false;

    const thinkingPromptText = userPrompt.trim() || undefined;

    const thinkingWeatherProp = thinkingWeather && (
      (typeof thinkingWeather.temp === 'number' && Number.isFinite(thinkingWeather.temp)) ||
      (typeof thinkingWeather.condition === 'string' && thinkingWeather.condition.trim().length > 0)
    )
      ? {
          ...(typeof thinkingWeather.temp === 'number' && Number.isFinite(thinkingWeather.temp)
            ? { temp: thinkingWeather.temp }
            : {}),
          ...(typeof thinkingWeather.condition === 'string' && thinkingWeather.condition.trim().length > 0
            ? { condition: thinkingWeather.condition }
            : {}),
        }
      : undefined;

    return (
      <View style={styles.container}>
        <StatusBar style="dark" />
        <LinearGradient
          colors={['#F8FAFF', '#F2F5FC', '#FFFFFF']}
          style={StyleSheet.absoluteFill}
        />
        {/* Full-screen: no header — animation bleeds edge-to-edge */}
        <SafeAreaView edges={['bottom', 'left', 'right']} style={{ flex: 1 }}>
          <Reanimated.View
            entering={reducedMotion ? undefined : FadeIn.duration(320)}
            style={{ flex: 1, overflow: 'hidden' }}
          >
            <View style={{ flex: 1, overflow: 'hidden' }}>
              <AIThinkingAnimation
                engine={devEngine}
                nvidiaVisual={devEngine !== 'stylist5' && nvidiaVisual === true}
                styleName={selectedStyleLabel}
                poolCount={thinkingPoolCount}
                poolHasMore={thinkingPoolHasMore}
                source={currentSource}
                sourceMode={thinkingSourceMode}
                occasionLabel={occasionLabel}
                sourceLabel={sourceLabel}
                weather={thinkingWeatherProp}
                budgetLabel={thinkingBudgetLabel}
                promptText={thinkingPromptText}
                anchorItem={thinkingAnchorProp}
                clothingItems={thinkingClothingItems}
                resolvedOutfits={resolvedRevealPreviews}
                topInset={insets.top}
              />
            </View>
            {/* Floating cancel — overlays animation, takes no layout space */}
            <SafeAreaView
              edges={['top', 'left', 'right']}
              style={{ position: 'absolute', top: 0, left: 0, right: 0, zIndex: 30 }}
              pointerEvents="box-none"
            >
              <View style={{ paddingHorizontal: 16, paddingTop: 8, alignItems: 'flex-start' }} pointerEvents="box-none">
                <TouchableOpacity
                  onPress={() => {
                    hadLoadingBeforeOutfitsRef.current = false;
                    setAcknowledgedOutfits(null);
                    cancelOutfitGeneration();
                  }}
                  style={styles.backButton}
                  hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
                  accessibilityRole="button"
                  accessibilityLabel={t('common.back')}
                >
                  <Ionicons name="chevron-back" size={22} color="#0A1931" />
                </TouchableOpacity>
              </View>
            </SafeAreaView>
          </Reanimated.View>
        </SafeAreaView>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <LinearGradient
        colors={['#F6FAFF', '#EEF4FF', '#FFFFFF']}
        style={StyleSheet.absoluteFill}
        pointerEvents="none"
      />
      <View pointerEvents="none" style={styles.backgroundOrbTop} />
      <View pointerEvents="none" style={styles.backgroundOrbBottom} />

      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        style={{ flex: 1 }}
      >
      <SafeAreaView
        edges={['top', 'left', 'right']}
        style={{ flex: 1 }}
      >
        {/* Header — same 3-part centered pattern as main tabs */}
        <View style={styles.header}>
          <TouchableOpacity
            onPress={() => navigation.goBack()}
            style={styles.backButton}
            testID="aiSetupBack"
            accessibilityLabel={t('common.back')}
            accessibilityRole="button"
          >
            <Ionicons name="chevron-back" size={22} color="#0A1931" />
          </TouchableOpacity>
          <ScaledText style={styles.headerTitle}>{t('outfitMaker.aiStylist')}</ScaledText>
          <View style={styles.headerRight}>
            <Ionicons name="sparkles" size={20} color="#F59E0B" />
          </View>
        </View>

        {__DEV__ && process.env.EXPO_PUBLIC_STYLIST_DIAGNOSTICS === 'true' && <StylistRuntimeDiagnostic />}
        {/* Hero — live summary of the look being built */}
        <View style={styles.heroBlock}>
          <ScaledText style={styles.heroTitle}>
            {t('outfitMaker.newOutfit', { defaultValue: 'New outfit' })}
          </ScaledText>
          <ScaledText style={styles.heroSub} numberOfLines={1}>
            {getAiStyleLabel(selectedStyle, t)}
            {' · '}
            {currentSource === 'shop'
              ? t('outfitMaker.newShort', { defaultValue: 'New' })
              : t('outfitMaker.wardrobeShort', { defaultValue: 'Wardrobe' })}
            {' · '}
            {selectedOccasion
              ? getOccasionLabel(selectedOccasion, t)
              : t('outfitMaker.pickOccasion', { defaultValue: 'Pick an occasion' })}
            {weather ? ` · ${weather.temp}°C` : ''}
          </ScaledText>
        </View>

        {/* Planning context — shown when arriving from OutfitCalendar's Plan Outfit (travel/day planning) */}
        {planningDate && (
          <View style={{ paddingHorizontal: 20, marginBottom: 16 }}>
            <View style={styles.planningBanner}>
              <View style={styles.planningIconWrap}>
                <Ionicons name="calendar-outline" size={20} color="#173A65" />
              </View>
              <View style={{ flex: 1 }}>
                <ScaledText style={styles.planningTitle} minScale={0.65}>
                  {t('outfitMaker.planningFor', {
                    defaultValue: 'Planning for {{date}}',
                    date: formatPlanningDate(planningDate),
                  })}
                </ScaledText>
                <ScaledText style={styles.planningSubtitle} minScale={0.65}>
                  {t('outfitMaker.planningSubtitle', {
                    defaultValue: 'Generated looks will be saved back to this day',
                  })}
                </ScaledText>
              </View>
              <View style={styles.planningBadge}>
                <Ionicons name="airplane-outline" size={12} color="#173A65" />
                <ScaledText style={styles.planningBadgeText} minScale={0.65}>
                  {t('outfitMaker.tripDay', { defaultValue: 'Trip day' })}
                </ScaledText>
              </View>
            </View>
          </View>
        )}

        {/* Anchor item preview — shown when navigated from MyClosetScreen */}
        {baseItem && (
          <View style={{ paddingHorizontal: 20, marginBottom: 16 }}>
            <View style={styles.anchorBanner}>
              {baseItem.imageUrl ? (
                <Image
                  source={{ uri: baseItem.imageUrl }}
                  style={styles.anchorImage}
                  resizeMode="cover"
                />
              ) : (
                <View style={[styles.anchorImage, { backgroundColor: '#F3F6FA', alignItems: 'center', justifyContent: 'center' }]}>
                  <Ionicons name="shirt-outline" size={24} color="#C8D0DA" />
                </View>
              )}
              <View style={{ flex: 1, marginLeft: 12 }}>
                <ScaledText style={styles.anchorLabel} minScale={0.65}>{t('outfitMaker.anchorItem', { defaultValue: 'Anchor item' })}</ScaledText>
                <ScaledText style={styles.anchorName} numberOfLines={1} minScale={0.65}>
                  {baseItem.name || baseItem.type || t('common.clothingItem')}
                </ScaledText>
              </View>
              <View style={styles.anchorBadge}>
                <Ionicons name="lock-closed" size={12} color="#007AFF" />
                <ScaledText style={styles.anchorBadgeText} minScale={0.65}>{t('outfitMaker.locked', { defaultValue: 'Locked' })}</ScaledText>
              </View>
            </View>
          </View>
        )}

        {/* ── Single-page setup: source + style + occasion ───────────── */}
        <Reanimated.View
          key="setup-single"
          entering={FadeIn.duration(300)}
          exiting={FadeOutUp.duration(280)}
          style={{ flex: 1 }}
        >
          <ScrollView showsVerticalScrollIndicator={false} contentContainerStyle={{ paddingHorizontal: 20, paddingBottom: 16 }}>
            {/* Source — compact segmented control */}
            <View style={styles.sourceSegment}>
              {(
                [
                  {
                    id: 'wardrobe',
                    icon: 'shirt-outline',
                    label: t('outfitMaker.fromWardrobe', { defaultValue: 'From wardrobe' }),
                  },
                  {
                    id: 'shop',
                    icon: 'bag-handle-outline',
                    label: t('outfitMaker.newClothing', { defaultValue: 'New clothing' }),
                  },
                ] as const
              ).map((opt) => {
                const on = currentSource === opt.id;
                return (
                  <TouchableOpacity
                    key={opt.id}
                    testID={`stylistSource-${opt.id}`}
                    accessibilityRole="button"
                    accessibilityLabel={opt.label}
                    accessibilityState={{selected:on}}
                    activeOpacity={0.85}
                    onPress={() => {
                      Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                      setError('');
                      setCurrentSource(opt.id);
                    }}
                    style={[styles.sourceSegBtn, on && styles.sourceSegBtnActive]}
                  >
                    <Ionicons name={opt.icon as any} size={18} color={on ? '#FFFFFF' : '#0A1931'} />
                    <ScaledText style={[styles.sourceSegText, on && styles.sourceSegTextActive]}>
                      {opt.label}
                    </ScaledText>
                  </TouchableOpacity>
                );
              })}
            </View>

              {/* ── Where are you going? — 2 visible, rest in dropdown ─── */}
              <ScaledText style={[styles.setupSectionLabel, { marginTop: 24 }]}>
                {t('outfitMaker.whereGoing')}
              </ScaledText>
              {(() => {
                const quizIds = (Array.isArray(quizOccasions) ? quizOccasions : []).filter((id) =>
                  availableOccasions.some((o) => o.id === id),
                );
                const fillPool: string[] = [...quizIds];
                for (const o of availableOccasions) {
                  if (!fillPool.includes(o.id as string)) fillPool.push(o.id as string);
                }
                // Selected occasion always stays visible.
                let visibleIds = fillPool.slice(0, 2);
                if (selectedOccasion && !visibleIds.includes(selectedOccasion)) {
                  visibleIds = [selectedOccasion, ...fillPool.filter((id) => id !== selectedOccasion)].slice(0, 2);
                }
                const hiddenOnes = availableOccasions.filter((o) => !visibleIds.includes(o.id as string));
                const visibleList = availableOccasions.filter((o) => visibleIds.includes(o.id as string));
                const renderOccTile = (occ: (typeof OCCASION_PRESETS)[number]) => {
                  const on = selectedOccasion === occ.id;
                  return (
                    <TouchableOpacity
                      key={occ.id}
                      testID={`stylistOccasion-${occ.id}`}
                      activeOpacity={0.85}
                      onPress={() => {
                        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                        setError('');
                        const nextOccasion = on ? undefined : (occ.id as string);
                        reconcilePromptForChips(selectedStyle, nextOccasion);
                        setSelectedOccasion(nextOccasion);
                        commentEditedRef.current = false;
                      }}
                      style={[styles.bigTile, on && styles.bigTileSelected]}
                    >
                      <View style={[styles.bigTileIcon, on && styles.bigTileIconActive]}>
                        <Ionicons name={occ.icon as any} size={20} color={on ? '#FFFFFF' : '#173A65'} />
                      </View>
                      <ScaledText style={[styles.bigTileLabel, on && styles.bigTileLabelActive]}>
                        {getOccasionLabel(occ.id, t)}
                      </ScaledText>
                      {on && (
                        <View style={styles.bigTileCheck}>
                          <Ionicons name="checkmark" size={12} color="#FFFFFF" />
                        </View>
                      )}
                    </TouchableOpacity>
                  );
                };
                return (
                  <View>
                    <View style={styles.tileRow}>
                      {visibleList.map(renderOccTile)}
                    </View>
                    {hiddenOnes.length > 0 && <TouchableOpacity
                      activeOpacity={0.75}
                      onPress={() => {
                        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                        setShowAllOccasions((v) => !v);
                      }}
                      style={styles.moreToggle}
                      testID="stylistMoreOccasions"
                      accessibilityRole="button"
                      accessibilityLabel={t('outfitMaker.moreOccasions', { defaultValue: 'More occasions' })}
                    >
                      <ScaledText style={styles.moreToggleText}>
                        {showAllOccasions
                          ? t('outfitMaker.lessOccasions', { defaultValue: 'Less' })
                          : t('outfitMaker.moreCount', {
                              defaultValue: 'More ({{count}})',
                              count: hiddenOnes.length,
                            })}
                      </ScaledText>
                      <Ionicons
                        name={showAllOccasions ? 'chevron-up' : 'chevron-down'}
                        size={16}
                        color="#173A65"
                      />
                    </TouchableOpacity>}
                    {showAllOccasions && (
                      <Reanimated.View entering={FadeInUp.duration(250)} exiting={FadeOut.duration(200)}>
                        <View style={styles.tileRow}>
                          {hiddenOnes.map(renderOccTile)}
                        </View>
                      </Reanimated.View>
                    )}
                  </View>
                );
              })()}

              {/* ── Your style — one featured card ─────────────────────── */}
              <ScaledText style={[styles.setupSectionLabel, { marginTop: 24 }]}>
                {t('outfitMaker.yourStyle', { defaultValue: 'Your style' })}
              </ScaledText>
              {(() => {
                const allStyles = availableStyles;
                if (!allStyles.length) return null;
                // Quiz style first, then list order.
                const fillPool = [...allStyles].sort((a, b) => {
                  if (a.id === quizStyleDefault) return -1;
                  if (b.id === quizStyleDefault) return 1;
                  return 0;
                });
                // Selected style always stays visible.
                let visibleStyles = fillPool.slice(0, 1);
                if (selectedStyle && !visibleStyles.some((s) => s.id === selectedStyle)) {
                  visibleStyles = [
                    fillPool.find((s) => s.id === selectedStyle) || fillPool[0],
                    ...fillPool.filter((s) => s.id !== selectedStyle),
                  ].slice(0, 1);
                }
                const hiddenStyles = allStyles.filter((s) => !visibleStyles.some((v) => v.id === s.id));
                const activeStyle = visibleStyles[0] || fillPool[0];
                return (
                  <View>
                    {/* Featured style card — the one defining your look */}
                    <TouchableOpacity
                      testID={`stylistStyle-${activeStyle.id}`}
                      activeOpacity={0.9}
                      onPress={() => {
                        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                        setError('');
                        reconcilePromptForChips(activeStyle.id, selectedOccasion);
                        setSelectedStyle(activeStyle.id);
                        commentEditedRef.current = false;
                      }}
                      style={styles.featureCard}
                    >
                      <View style={styles.featureIcon}>
                        <Ionicons name={activeStyle.icon as any} size={26} color="#FFFFFF" />
                      </View>
                      <View style={{ flex: 1, marginLeft: 14 }}>
                        <ScaledText style={styles.featureName}>{getAiStyleLabel(activeStyle.id, t)}</ScaledText>
                        {quizStyleDefault === activeStyle.id && quizPersonality ? (
                          <View style={[styles.quizBadge, { alignSelf: 'flex-start', marginTop: 6 }]}>
                            <Ionicons name="sparkles" size={11} color="#FFFFFF" />
                            <ScaledText style={styles.quizBadgeText}>
                              {t('outfitMaker.fromQuiz', { defaultValue: 'From quiz' })}
                            </ScaledText>
                          </View>
                        ) : null}
                      </View>
                      <View style={styles.featureRadio}>
                        <View style={styles.featureRadioDot} />
                      </View>
                    </TouchableOpacity>
                    {hiddenStyles.length > 0 && <TouchableOpacity
                      activeOpacity={0.75}
                      onPress={() => {
                        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                        setShowAllStyles((v) => !v);
                      }}
                      style={styles.moreToggle}
                      testID="stylistMoreStyles"
                      accessibilityRole="button"
                    >
                      <ScaledText style={styles.moreToggleText}>
                        {showAllStyles
                          ? t('outfitMaker.lessOccasions', { defaultValue: 'Less' })
                          : t('outfitMaker.moreCount', {
                              defaultValue: 'More ({{count}})',
                              count: hiddenStyles.length,
                            })}
                      </ScaledText>
                      <Ionicons
                        name={showAllStyles ? 'chevron-up' : 'chevron-down'}
                        size={16}
                        color="#173A65"
                      />
                    </TouchableOpacity>}
                    {showAllStyles && (
                      <Reanimated.View entering={FadeInUp.duration(250)} exiting={FadeOut.duration(200)}>
                        <View style={styles.formGroup}>
                          {hiddenStyles.map((styleObj, i) => {
                            const isSelected = selectedStyle === styleObj.id;
                            return renderCheckRow(
                              styleObj.id,
                              styleObj.icon,
                              getAiStyleLabel(styleObj.id, t),
                              isSelected,
                              () => {
                                setError('');
                                reconcilePromptForChips(styleObj.id, selectedOccasion);
                                setSelectedStyle(styleObj.id);
                                commentEditedRef.current = false;
                              },
                              i > 0,
                            );
                          })}
                        </View>
                      </Reanimated.View>
                    )}
                  </View>
                );
              })()}

              {/* Details input — grouped text field, no header */}
              <View style={[styles.formGroup, { marginTop: 24 }]}>
                <TextInput
                  testID="stylistCommentInput"
                  style={styles.detailsInput}
                  placeholder={t('outfitMaker.promptPlaceholderShort', {
                    defaultValue: "Where you're going and the style you want…",
                  })}
                  placeholderTextColor={D.textSecondary}
                  value={userPrompt}
                  onChangeText={(text) => {
                    commentEditedRef.current = true;
                    promptRef.current = text;
                    setUserPrompt(text);
                  }}
                  onChange={(e) => {
                    const nativeText = (e as any)?.nativeEvent?.text;
                    if (typeof nativeText === 'string') promptRef.current = nativeText;
                  }}
                  multiline
                  numberOfLines={3}
                  textAlignVertical="top"
                  returnKeyType="done"
                  onSubmitEditing={() => handleGeneratePress()}
                />
              </View>

              {currentSource === 'shop' && (
                <View style={[styles.formGroup, {marginTop: 12, padding: 14}]}>
                  <ScaledText style={{color: D.textPrimary, fontWeight: '700', marginBottom: 4}}>
                    {t('outfitMaker.optionalBudget', {defaultValue: 'Budget for one complete outfit (optional)'})}
                  </ScaledText>
                  <TextInput
                    testID="stylistBudgetAmount"
                    accessibilityLabel={t('outfitMaker.budgetAmount', {defaultValue: 'Maximum outfit spend'})}
                    style={[styles.detailsInput, {minHeight: 48, paddingVertical: 8}]}
                    placeholder={t('outfitMaker.noBudget', {defaultValue: 'No budget set'})}
                    placeholderTextColor={D.textSecondary}
                    keyboardType="decimal-pad"
                    value={budgetAmount}
                    onChangeText={setBudgetAmount}
                  />
                  <View style={{flexDirection:'row', flexWrap:'wrap', gap:6}}>
                    {(['UZS','USD','EUR','GBP'] as const).map(currency => (
                      <TouchableOpacity key={currency} testID={`stylistBudgetCurrency-${currency}`}
                        accessibilityRole="radio" accessibilityState={{checked:budgetCurrency===currency}}
                        accessibilityLabel={`${t('outfitMaker.budgetCurrency', {defaultValue:'Budget currency'})}: ${currency}`}
                        onPress={() => setBudgetCurrency(currency)}
                        style={{paddingHorizontal:12,paddingVertical:7,borderRadius:10,
                          backgroundColor:budgetCurrency===currency?D.accent:'rgba(23,58,101,0.08)'}}>
                        <ScaledText style={{color:budgetCurrency===currency?'#FFF':D.textPrimary,fontWeight:'700'}}>{currency}</ScaledText>
                      </TouchableOpacity>
                    ))}
                  </View>
                </View>
              )}


            {STYLIST6_DEV_ENABLED ? (
              <View style={[styles.formGroup, {marginTop: 12, padding: 14}]}>
                <ScaledText style={{color: D.textPrimary, fontWeight: '700', marginBottom: 4}}>
                  {'Engine (dev only)'}
                </ScaledText>
                <View style={{flexDirection:'row', gap:6}}>
                  {(['stylist6cloud','stylist6'] as const).map(engine => (
                    <TouchableOpacity key={engine} testID={`stylistEnginePick-${engine}`}
                      accessibilityRole="radio" accessibilityState={{checked:devEngine===engine}}
                      accessibilityLabel={engine === 'stylist6' ? 'Stylist 6 local' : 'Stylist 6 cloud staging'}
                      onPress={() => setDevEngine(engine)}
                      style={{paddingHorizontal:12,paddingVertical:7,borderRadius:10,
                        backgroundColor:devEngine===engine?D.accent:'rgba(23,58,101,0.08)'}}>
                      <ScaledText style={{color:devEngine===engine?'#FFF':D.textPrimary,fontWeight:'700'}}>
                        {engine === 'stylist6' ? 'Stylist 6 (local)' : 'Stylist 6 (cloud)'}
                      </ScaledText>
                    </TouchableOpacity>
                  ))}
                </View>
                <ScaledText style={{color: D.textSecondary, fontSize: 12, marginTop: 6}}>
                  {'Defaults to local V3 Visual-First bridge (127.0.0.1:3127) in simulator dev builds. Failures are shown, never replaced.'}
                </ScaledText>
                <TouchableOpacity testID="stylistNvidiaToggle"
                  accessibilityRole="checkbox" accessibilityState={{checked: nvidiaVisual, disabled: devEngine !== 'stylist6' && devEngine !== 'stylist6cloud'}}
                  accessibilityLabel="NVIDIA visual review (Stylist 6 dev only)"
                  onPress={() => setNvidiaVisual((v) => !v)}
                  style={{flexDirection:'row', alignItems:'center', gap:8, marginTop:10,
                    paddingHorizontal:12, paddingVertical:8, borderRadius:10,
                    backgroundColor: nvidiaVisual ? 'rgba(23,58,101,0.12)' : 'rgba(23,58,101,0.05)',
                    opacity: devEngine === 'stylist6' || devEngine === 'stylist6cloud' ? 1 : 0.45}}>
                  <View style={{width:18, height:18, borderRadius:5, borderWidth:1.5, borderColor: D.accent,
                    backgroundColor: nvidiaVisual ? D.accent : 'transparent', alignItems:'center', justifyContent:'center'}}>
                    {nvidiaVisual ? <Ionicons name="checkmark" size={13} color="#FFF" /> : null}
                  </View>
                  <View style={{flex:1}}>
                    <ScaledText style={{color: D.textPrimary, fontWeight:'700', fontSize:13}}>
                      {'NVIDIA visual review (optional)'}
                    </ScaledText>
                    <ScaledText style={{color: D.textSecondary, fontSize: 11}}>
                      {'Hosted Nemotron check on the dev bridge only. Stays off for Stylist 5.'}
                    </ScaledText>
                  </View>
                </TouchableOpacity>
              </View>
            ) : null}

            </ScrollView>
          </Reanimated.View>
          {/* Keep failures visible beside the retry action, outside scrolling choices. */}
          <View style={styles.stickyFooter}>
            {error ? <View accessibilityRole="alert" accessibilityLiveRegion="assertive" style={[styles.errorBox, { marginBottom: 12 }]}>
              <ScaledText style={styles.errorText}>{error}</ScaledText>
              {STYLIST6_DEV_ENABLED && lastFailureCode ? (
                <ScaledText testID="stylistFailureCode" style={[styles.errorText, { marginTop: 4, fontSize: 12 }]}>
                  {`code: ${lastFailureCode}`}
                </ScaledText>
              ) : null}
            </View> : null}
            <TouchableOpacity
              testID="stylistGenerate"
              activeOpacity={0.85}
              onPress={() => handleGeneratePress()}
              style={styles.generateButton}
            >
              <Ionicons name="sparkles" size={17} color="#FFF" />
              <ScaledText style={styles.generateButtonText}>
                {t('outfitMaker.generateOutfit', { defaultValue: 'Generate outfit' })}
              </ScaledText>
            </TouchableOpacity>
          </View>
      </SafeAreaView>
      </KeyboardAvoidingView>

    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#FFFFFF',
  },
  // Same page background as the 4 main tab screens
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
    bottom: 140,
    width: 300,
    height: 300,
    borderRadius: 150,
    backgroundColor: 'rgba(216, 229, 252, 0.34)',
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 10,
  },
  backButton: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(255,255,255,0.82)',
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: 'rgba(24,58,103,0.08)',
    shadowColor: '#173A65',
    shadowOffset: { width: 0, height: 6 },
    shadowOpacity: 0.06,
    shadowRadius: 12,
    elevation: 3,
  },
  thinkingBackButton: {
    backgroundColor: 'rgba(255, 255, 255, 0.10)',
    borderColor: 'rgba(255, 255, 255, 0.16)',
  },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '700',
    color: '#0A1931',
    letterSpacing: 0.3,
    textAlign: 'center',
  },
  headerRight: {
    width: 44,
    alignItems: 'flex-end',
    justifyContent: 'center',
  },
  sectionTitle: {
    ...LiquidGlass2026Theme.typography.scale.titleMedium,
    color: LiquidGlass2026Theme.colors.text.primary,
  },
  sectionSubtitle: {
    ...LiquidGlass2026Theme.typography.scale.bodySmall,
    color: LiquidGlass2026Theme.colors.text.secondary,
    marginTop: 4,
    lineHeight: 18,
  },

  // Anchor item banner (shown when navigated from MyClosetScreen)
  anchorBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(0, 122, 255, 0.07)',
    borderWidth: 1,
    borderColor: 'rgba(0, 122, 255, 0.2)',
    borderRadius: 16,
    padding: 12,
  },
  anchorImage: {
    width: 52,
    height: 52,
    borderRadius: 10,
    overflow: 'hidden',
  },
  anchorLabel: {
    fontSize: 11,
    fontWeight: '600',
    color: '#007AFF',
    textTransform: 'uppercase',
    letterSpacing: 0.5,
    marginBottom: 2,
  },
  anchorName: {
    fontSize: 15,
    fontWeight: '600',
    color: '#0A1931',
  },
  anchorBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: 'rgba(0, 122, 255, 0.12)',
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 8,
  },
  anchorBadgeText: {
    fontSize: 11,
    fontWeight: '700',
    color: '#007AFF',
  },

  // Planning context banner (shown when arriving from OutfitCalendar Plan Outfit)
  planningBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(255,255,255,0.88)',
    borderWidth: 1,
    borderColor: 'rgba(24,58,103,0.08)',
    borderRadius: 16,
    padding: 12,
    gap: 12,
  },
  planningIconWrap: {
    width: 40,
    height: 40,
    borderRadius: 12,
    backgroundColor: 'rgba(23,58,101,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  planningTitle: {
    fontSize: 14,
    fontWeight: '700',
    color: '#0A1931',
  },
  planningSubtitle: {
    fontSize: 12,
    fontWeight: '500',
    color: '#4B5563',
    marginTop: 2,
  },
  planningBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: 'rgba(23,58,101,0.08)',
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 8,
  },
  planningBadgeText: {
    fontSize: 11,
    fontWeight: '700',
    color: '#173A65',
  },

  // Toggle Styles (Matching CreateAvatarScreen)
  viewToggleWrap: {
    flexDirection: "row",
    alignSelf: "center",
    borderRadius: 24,
    padding: 6,
    marginTop: 24,
    marginBottom: 8,
    overflow: "hidden",
    backgroundColor: "rgba(255,255,255,0.6)",
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.8)",
    zIndex: 10,
    width: width - 40,
  },
  viewToggleOption: {
    flex: 1,
    paddingVertical: 12,
    alignItems: 'center',
    borderRadius: 18,
  },
  viewToggleActive: {
    backgroundColor: "#fff",
    ...SpatialElevation.getShadow(SpatialElevation.levels.card),
  },
  viewToggleText: {
    fontSize: 15,
    fontWeight: "600",
    color: LiquidGlass2026Theme.colors.text.secondary,
  },
  viewToggleTextActive: {
    color: LiquidGlass2026Theme.colors.text.primary,
  },

  // User Prompt Card
  promptCard: {
    borderRadius: 20,
    backgroundColor: 'rgba(255, 255, 255, 0.8)',
    borderWidth: 1,
    borderColor: 'rgba(43, 92, 233, 0.15)',
    padding: 16,
    ...SpatialElevation.getShadow(SpatialElevation.levels.surface),
  },
  // Minimal details input — flat fill inside the sheet
  promptCardMinimal: {
    borderRadius: 20,
    backgroundColor: '#F4F7FB',
    borderWidth: 1,
    borderColor: 'transparent',
    paddingHorizontal: 18,
    paddingVertical: 14,
    marginTop: 0,
  },
  promptHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginBottom: 10,
  },
  promptTitle: {
    fontSize: 14,
    fontWeight: '600',
    color: LiquidGlass2026Theme.colors.text.primary,
  },
  promptInput: {
    fontSize: 14,
    color: LiquidGlass2026Theme.colors.text.primary,
    lineHeight: 20,
    minHeight: 48,
    padding: 0,
  },
  promptSubmitButtonText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#fff',
  },
  promptSubmitButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    marginTop: 10,
    paddingVertical: 10,
    paddingHorizontal: 16,
    borderRadius: 12,
    overflow: 'hidden',
    ...SpatialElevation.getShadow(SpatialElevation.levels.raised),
  },

  // Auto-Mode Vibe Cards
  vibeCard: {
    marginBottom: 16,
    borderRadius: 24,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E5E7EB',
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.05,
    shadowRadius: 12,
    elevation: 2,
  },
  vibeCardInner: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 14,
    paddingRight: 18,
  },
  vibeIconWrap: {
    width: 52,
    height: 52,
    borderRadius: 16,
    backgroundColor: '#0A1931',
    alignItems: 'center',
    justifyContent: 'center',
  },
  vibeTitle: {
    fontSize: 16,
    fontWeight: '700',
    color: '#0A1931',
    marginBottom: 4,
    letterSpacing: -0.2,
  },
  vibeDesc: {
    fontSize: 13,
    color: '#4B5563',
    lineHeight: 18,
  },

  gridContainer: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    paddingHorizontal: 16,
    paddingTop: 8,
  },
  gridItemWrap: {
    width: '33.33%',
    padding: 6,
  },
  gridItem: {
    aspectRatio: 1,
    backgroundColor: 'rgba(255,255,255,0.8)',
    borderRadius: LiquidGlass2026Theme.radius.md,
    borderWidth: 1,
    borderColor: LiquidGlass2026Theme.colors.border.subtle,
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
    ...SpatialElevation.getShadow(SpatialElevation.levels.surface),
  },
  gridItemActive: {
    borderColor: LiquidGlass2026Theme.colors.accent.primary,
    borderWidth: 2,
    backgroundColor: 'rgba(20, 30, 50, 0.05)',
    ...SpatialElevation.getShadow(SpatialElevation.levels.raised),
  },
  gridItemImage: {
    width: '90%',
    height: '90%',
  },
  checkBadge: {
    position: 'absolute',
    top: 6,
    right: 6,
    backgroundColor: LiquidGlass2026Theme.colors.accent.primary,
    borderRadius: LiquidGlass2026Theme.radius.full,
    padding: 3,
    ...SpatialElevation.getShadow(SpatialElevation.levels.floating),
  },
  errorBox: {
    backgroundColor: '#FEF2F2',
    padding: 16,
    borderRadius: LiquidGlass2026Theme.radius.md,
    borderLeftWidth: 4,
    borderLeftColor: LiquidGlass2026Theme.colors.accent.error,
    ...SpatialElevation.getShadow(SpatialElevation.levels.raised),
  },
  errorText: {
    color: LiquidGlass2026Theme.colors.accent.error,
    ...LiquidGlass2026Theme.typography.scale.bodyMedium,
    fontWeight: '500',
  },
  // Results styles
  outfitCard: {
    marginBottom: 32,
    backgroundColor: LiquidGlass2026Theme.colors.background.elevated,
    borderRadius: LiquidGlass2026Theme.radius.card,
    overflow: 'hidden',
    ...SpatialElevation.getShadow(SpatialElevation.levels.card),
  },
  outfitImage: {
    width: '100%',
    height: 400,
  },
  matchBadge: {
    position: 'absolute',
    top: 16,
    right: 16,
    backgroundColor: 'rgba(0,0,0,0.7)',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: LiquidGlass2026Theme.radius.pill,
    ...SpatialElevation.getShadow(SpatialElevation.levels.raised),
  },
  matchBadgeText: {
    color: LiquidGlass2026Theme.colors.text.onDark,
    ...LiquidGlass2026Theme.typography.scale.labelMedium,
    fontWeight: '700',
  },
  outfitDesc: {
    ...LiquidGlass2026Theme.typography.scale.bodyMedium,
    color: LiquidGlass2026Theme.colors.text.primary,
    marginBottom: 12,
  },
  itemsLabel: {
    ...LiquidGlass2026Theme.typography.scale.titleSmall,
    color: LiquidGlass2026Theme.colors.text.secondary,
    marginBottom: 12,
  },
  includedItem: { // keeping old style around just in case
    marginRight: 12,
    width: 64,
    height: 64,
    borderRadius: LiquidGlass2026Theme.radius.md,
    backgroundColor: 'rgba(255,255,255,0.5)',
    borderWidth: 1,
    borderColor: LiquidGlass2026Theme.colors.border.subtle,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  includedItemImage: {
    width: '85%',
    height: '85%',
  },
  collageContainer: {
    flexDirection: 'column',
    alignItems: 'flex-start',
    marginBottom: 16,
    gap: 12, // RN >= 0.71 standard gap
  },
  collageRow: {
    flexDirection: 'row',
    gap: 12,
  },
  collageItem: {
    width: (width - 92) / 2, // 40px outer padding + 40px inner padding + 12px gap = 92px
    height: (width - 92) / 2,
    borderRadius: LiquidGlass2026Theme.radius.md,
    backgroundColor: 'rgba(255,255,255,0.5)',
    borderWidth: 1,
    borderColor: LiquidGlass2026Theme.colors.border.subtle,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  collageItemImage: {
    width: '100%',
    height: '100%',
  },

  // Category section styles for Build My Own
  categorySectionHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 20,
    marginBottom: 12,
    gap: 8,
  },
  categorySectionTitle: {
    ...LiquidGlass2026Theme.typography.scale.titleMedium,
    color: LiquidGlass2026Theme.colors.text.primary,
    flex: 1,
  },
  categorySectionBadge: {
    ...LiquidGlass2026Theme.typography.scale.labelMedium,
    color: LiquidGlass2026Theme.colors.text.secondary,
    backgroundColor: 'rgba(255,255,255,0.7)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: LiquidGlass2026Theme.radius.pill,
    borderWidth: 1,
    borderColor: LiquidGlass2026Theme.colors.border.subtle,
    overflow: 'hidden',
  },
  categoryGridItem: {
    width: (width - 80) / 3,
    height: (width - 80) / 3,
    backgroundColor: 'rgba(255,255,255,0.8)',
    borderRadius: LiquidGlass2026Theme.radius.md,
    borderWidth: 1,
    borderColor: LiquidGlass2026Theme.colors.border.subtle,
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
    ...SpatialElevation.getShadow(SpatialElevation.levels.surface),
  },
  categoryGridItemImage: {
    width: '90%',
    height: '90%',
  },

  stylingTipsBox: {
    backgroundColor: 'rgba(255,255,255,0.7)',
    padding: 16,
    borderRadius: LiquidGlass2026Theme.radius.md,
    borderWidth: 1,
    borderColor: LiquidGlass2026Theme.colors.border.glass,
    marginTop: 8,
  },
  stylingTipsText: {
    ...LiquidGlass2026Theme.typography.scale.bodyMedium,
    color: LiquidGlass2026Theme.colors.text.secondary,
  },
  wishlistButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 16,
    paddingVertical: 14,
    borderRadius: LiquidGlass2026Theme.radius.pill,
    borderWidth: 1,
    borderColor: LiquidGlass2026Theme.colors.border.subtle,
    backgroundColor: 'rgba(255,255,255,0.5)',
    gap: 8,
  },
  wishlistButtonText: {
    ...LiquidGlass2026Theme.typography.scale.labelLarge,
    color: LiquidGlass2026Theme.colors.text.primary,
    fontWeight: '600',
  },

  // ── Liquid Glass Result Card Styles ──────────────────────────────
  orbTop: {
    position: 'absolute',
    width: 220,
    height: 220,
    borderRadius: 110,
    left: -60,
  },
  orbBottom: {
    position: 'absolute',
    width: 280,
    height: 280,
    borderRadius: 140,
    right: -80,
    bottom: 100,
  },
  lookCard: {
    backgroundColor: '#FFFFFF',
    borderRadius: 26,
    padding: 16,
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.06)',
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.06,
    shadowRadius: 18,
    elevation: 4,
  },
  lookCardHeader: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    justifyContent: 'space-between',
    gap: 10,
    marginBottom: 12,
  },
  lookTitleGroup: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 9,
  },
  lookIndexBadge: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 8,
    backgroundColor: '#F2F5F7',
    flexShrink: 0,
  },
  lookIndexBadgeText: {
    fontSize: 11.5,
    fontWeight: '800',
    color: '#102A40',
    letterSpacing: 0.4,
  },
  budgetPillWrap: {
    marginTop: 6,
    alignItems: 'center',
  },
  budgetPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 12,
    paddingVertical: 5,
    borderRadius: 99,
    backgroundColor: 'rgba(255,255,255,0.88)',
    borderWidth: 1,
    borderColor: 'rgba(43,92,233,0.16)',
  },
  budgetPillText: {
    fontSize: 12,
    fontWeight: '700',
    color: '#0A1931',
  },
  weatherChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: '#F4F7FB',
    paddingHorizontal: 9,
    paddingVertical: 5,
    borderRadius: LiquidGlass2026Theme.radius.pill,
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.07)',
    flexShrink: 0,
  },
  weatherChipText: {
    fontSize: 11.5,
    color: LiquidGlass2026Theme.colors.text.secondary,
    fontWeight: '600',
  },
  cardMetaSection: {
    marginTop: 2,
    paddingTop: 10,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: 'rgba(15,23,42,0.08)',
  },
  cardMetaRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
  },
  cardTotalCol: {
    flex: 1,
    gap: 2,
  },
  priceRowLabel: {
    fontSize: 11,
    fontWeight: '600',
    color: LiquidGlass2026Theme.colors.text.secondary,
    textTransform: 'uppercase',
    letterSpacing: 0.4,
  },
  priceRowValue: {
    fontSize: 16,
    color: '#0A1931',
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  actionRow: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 10,
  },
  primaryAction: {
    flex: 1,
    height: 42,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingHorizontal: 12,
    borderRadius: 13,
    backgroundColor: '#F2F5F7',
    borderWidth: 1,
    borderColor: 'rgba(16,42,64,0.08)',
  },
  primaryActionText: {
    color: '#102A40',
    fontWeight: '600',
    fontSize: 13,
  },
  secondaryAction: {
    flex: 1,
    height: 42,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingHorizontal: 12,
    borderRadius: 13,
    backgroundColor: '#F2F5F7',
    borderWidth: 1,
    borderColor: 'rgba(16,42,64,0.08)',
  },
  secondaryActionText: {
    color: '#102A40',
    fontSize: 13,
    fontWeight: '600',
  },
  mannequinTryOnAction: {
    marginTop: 14,
    height: 48,
    borderRadius: 15,
    backgroundColor: '#122F45',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingHorizontal: 16,
  },
  mannequinTryOnActionText: {
    color: '#FFFFFF',
    fontSize: 14.5,
    fontWeight: '700',
  },

  // ── Calendar Modal Styles ──────────────────────────────────────
  modalOverlay: {
    flex: 1,
    justifyContent: 'flex-end',
  },
  modalCard: {
    backgroundColor: 'rgba(255,255,255,0.85)',
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    paddingHorizontal: 20,
    paddingTop: 24,
    paddingBottom: 28,
    marginHorizontal: 0,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.5)',
    ...SpatialElevation.getShadow(SpatialElevation.levels.floating),
  },
  modalTitle: {
    ...LiquidGlass2026Theme.typography.scale.titleMedium,
    color: LiquidGlass2026Theme.colors.text.primary,
    textAlign: 'center',
    marginBottom: 2,
  },
  modalSubtitle: {
    ...LiquidGlass2026Theme.typography.scale.bodySmall,
    color: LiquidGlass2026Theme.colors.text.secondary,
    textAlign: 'center',
    marginBottom: 16,
  },
  datePickerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: 'rgba(255,255,255,0.6)',
    borderRadius: LiquidGlass2026Theme.radius.md,
    paddingVertical: 12,
    paddingHorizontal: 16,
    marginBottom: 16,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.4)',
  },
  datePickerValue: {
    ...LiquidGlass2026Theme.typography.scale.bodyMedium,
    color: LiquidGlass2026Theme.colors.text.primary,
    fontWeight: '600',
  },
  modalActions: {
    flexDirection: 'row',
    gap: 12,
  },
  modalCancel: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: LiquidGlass2026Theme.radius.pill,
    backgroundColor: 'rgba(255,255,255,0.6)',
    alignItems: 'center',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.4)',
  },
  modalCancelText: {
    ...LiquidGlass2026Theme.typography.scale.labelLarge,
    fontSize: 13,
    color: LiquidGlass2026Theme.colors.text.primary,
    fontWeight: '600',
  },
  modalConfirm: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: LiquidGlass2026Theme.radius.pill,
    overflow: 'hidden',
    alignItems: 'center',
  },
  modalConfirmText: {
    color: '#FFFFFF',
    ...LiquidGlass2026Theme.typography.scale.labelLarge,
    fontSize: 13,
    fontWeight: '700',
  },
  collectionGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
    justifyContent: 'center',
    paddingVertical: 16,
  },
  collectionOption: {
    width: (Dimensions.get('window').width - 112) / 3 - 6,
    paddingVertical: 18,
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.4)',
    gap: 6,
  },
  collectionOptionText: {
    fontSize: 13,
    fontWeight: '600',
    color: LiquidGlass2026Theme.colors.text.primary,
    textAlign: 'center',
  },

  // ── New staged Create flow ─────────────────────────────────────────
  stepDotsRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    marginBottom: 16,
  },
  stepDotWrap: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  stepDot: {
    width: 26,
    height: 26,
    borderRadius: 13,
    backgroundColor: 'rgba(10,25,49,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  stepDotActive: {
    backgroundColor: '#0A1931',
  },
  stepDotDone: {
    backgroundColor: '#10B981',
  },
  stepDotNum: {
    fontSize: 12,
    fontWeight: '700',
    color: '#64748B',
  },
  stepDotNumActive: {
    color: '#FFF',
  },
  stepDotLabel: {
    fontSize: 12,
    fontWeight: '600',
    color: '#94A3B8',
  },
  stepDotLabelActive: {
    color: '#0A1931',
  },
  stepDotLine: {
    flex: 1,
    height: 1.5,
    backgroundColor: 'rgba(10,25,49,0.1)',
    marginHorizontal: 8,
  },
  setupSectionLabel: {
    fontSize: 13,
    fontWeight: '500',
    color: '#8E8E93',
    letterSpacing: 0.6,
    textTransform: 'uppercase',
    marginBottom: 8,
    marginTop: 6,
  },
  // Hero header with live look summary
  heroBlock: {
    paddingHorizontal: 20,
    paddingTop: 10,
    paddingBottom: 18,
  },
  heroTitle: {
    fontSize: 28,
    fontWeight: '800',
    color: '#0A1931',
    letterSpacing: -0.8,
  },
  heroSub: {
    fontSize: 13,
    fontWeight: '500',
    color: '#8E8E93',
    marginTop: 4,
  },
  // Bold occasion tiles (2-up row, wraps to grid when expanded)
  tileRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  bigTile: {
    flexGrow: 1,
    flexBasis: '46%',
    minHeight: 88,
    backgroundColor: '#FFFFFF',
    borderRadius: 22,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.7)',
    padding: 14,
    justifyContent: 'space-between',
    gap: 10,
    shadowColor: '#173A65',
    shadowOffset: { width: 0, height: 10 },
    shadowOpacity: 0.08,
    shadowRadius: 18,
    elevation: 5,
  },
  bigTileSelected: {
    backgroundColor: '#0A1931',
    borderColor: '#0A1931',
    shadowOpacity: 0.22,
  },
  bigTileIcon: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: 'rgba(23,58,101,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  bigTileIconActive: {
    backgroundColor: 'rgba(255,255,255,0.16)',
  },
  bigTileLabel: {
    fontSize: 15,
    fontWeight: '700',
    color: '#0A1931',
    letterSpacing: -0.2,
  },
  bigTileLabelActive: {
    color: '#FFFFFF',
  },
  bigTileCheck: {
    position: 'absolute',
    top: 12,
    right: 12,
    width: 22,
    height: 22,
    borderRadius: 11,
    backgroundColor: 'rgba(255,255,255,0.2)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  // Featured style card
  featureCard: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#0A1931',
    borderRadius: 24,
    padding: 16,
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: 12 },
    shadowOpacity: 0.25,
    shadowRadius: 20,
    elevation: 8,
  },
  featureIcon: {
    width: 56,
    height: 56,
    borderRadius: 18,
    backgroundColor: 'rgba(255,255,255,0.14)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  featureName: {
    fontSize: 18,
    fontWeight: '800',
    color: '#FFFFFF',
    letterSpacing: -0.3,
  },
  featureRadio: {
    width: 24,
    height: 24,
    borderRadius: 12,
    borderWidth: 2,
    borderColor: 'rgba(255,255,255,0.7)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  featureRadioDot: {
    width: 12,
    height: 12,
    borderRadius: 6,
    backgroundColor: '#FFFFFF',
  },
  // iOS grouped-list section card
  formGroup: {
    backgroundColor: '#FFFFFF',
    borderRadius: 16,
    borderWidth: 1,
    borderColor: 'rgba(23,58,101,0.1)',
    overflow: 'hidden',
    shadowColor: '#173A65',
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.06,
    shadowRadius: 16,
    elevation: 4,
  },
  formRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    minHeight: 54,
    paddingVertical: 12,
    paddingHorizontal: 16,
  },
  formRowIcon: {
    width: 30,
    height: 30,
    borderRadius: 9,
    backgroundColor: 'rgba(23,58,101,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  formRowLabel: {
    fontSize: 16,
    color: '#0A1931',
  },
  rowDivider: {
    height: StyleSheet.hairlineWidth,
    backgroundColor: 'rgba(23,58,101,0.1)',
    marginLeft: 58,
  },
  detailsInput: {
    paddingHorizontal: 16,
    paddingVertical: 14,
    fontSize: 16,
    lineHeight: 22,
    minHeight: 88,
    color: '#0A1931',
  },
  setupSectionHeaderRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 0,
  },
  // One floating sheet holds the whole form; hairline dividers split sections
  sheetCard: {
    backgroundColor: '#FFFFFF',
    borderRadius: 28,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.7)',
    padding: 18,
    shadowColor: '#173A65',
    shadowOffset: { width: 0, height: 14 },
    shadowOpacity: 0.1,
    shadowRadius: 24,
    elevation: 8,
  },
  sheetDivider: {
    height: 1,
    backgroundColor: '#EDF1F6',
    marginVertical: 20,
  },
  // Pinned bottom CTA bar
  stickyFooter: {
    paddingHorizontal: 20,
    paddingTop: 12,
    paddingBottom: 20,
    backgroundColor: 'rgba(255,255,255,0.94)',
    borderTopWidth: 1,
    borderTopColor: 'rgba(23,58,101,0.08)',
  },
  sourceRow: {
    flexDirection: 'row',
    gap: 10,
  },
  sourceCard: {
    flex: 1,
    backgroundColor: 'rgba(255,255,255,0.95)',
    borderRadius: 24,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.7)',
    padding: 16,
    alignItems: 'flex-start',
    position: 'relative',
    shadowColor: '#173A65',
    shadowOffset: { width: 0, height: 10 },
    shadowOpacity: 0.08,
    shadowRadius: 18,
    elevation: 5,
  },
  sourceCardSelected: {
    borderColor: '#173A65',
    borderWidth: 2,
    backgroundColor: '#FFFFFF',
    shadowOpacity: 0.14,
  },
  sourceIconWrap: {
    width: 52,
    height: 52,
    borderRadius: 17,
    backgroundColor: 'rgba(23,58,101,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 12,
  },
  sourceIconWrapSelected: {
    backgroundColor: '#173A65',
  },
  sourceTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: '#0A1931',
    letterSpacing: -0.2,
  },
  sourceTitleSelected: {
    color: '#0A1931',
  },
  sourceCount: {
    fontSize: 12,
    color: '#64748B',
    marginTop: 2,
  },
  sourceCheck: {
    position: 'absolute',
    top: 12,
    right: 12,
    width: 22,
    height: 22,
    borderRadius: 11,
    backgroundColor: '#173A65',
    alignItems: 'center',
    justifyContent: 'center',
  },
  quizBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: '#0A1931',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 99,
  },
  quizBadgeText: {
    fontSize: 11,
    fontWeight: '700',
    color: '#FFFFFF',
  },
  vibeCardSelected: {
    borderColor: '#0A1931',
    borderWidth: 1.5,
    backgroundColor: 'rgba(10,25,49,0.04)',
  },
  vibeIconWrapSelected: {
    backgroundColor: '#2B5CE9',
  },
  quizDot: {
    backgroundColor: 'rgba(23,58,101,0.1)',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 8,
  },
  quizDotText: {
    fontSize: 9,
    fontWeight: '800',
    color: '#173A65',
    letterSpacing: 0.5,
  },
  radioOuter: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 1.5,
    borderColor: '#CBD5E1',
    alignItems: 'center',
    justifyContent: 'center',
    marginLeft: 8,
  },
  radioOuterSelected: {
    borderColor: '#0A1931',
  },
  radioInner: {
    width: 12,
    height: 12,
    borderRadius: 6,
    backgroundColor: '#0A1931',
  },
  // Flat style rows: icon + name + radio (single tap, no dropdown)
  styleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    backgroundColor: '#F4F7FB',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: 'transparent',
    paddingHorizontal: 14,
    paddingVertical: 13,
    marginBottom: 10,
  },
  styleRowSelected: {
    borderColor: '#0A1931',
    backgroundColor: '#0A1931',
    shadowOpacity: 0.2,
    shadowRadius: 16,
  },
  styleRowIcon: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(23,58,101,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  styleRowIconSelected: {
    backgroundColor: 'rgba(255,255,255,0.16)',
  },
  styleRowTitle: {
    fontSize: 14,
    fontWeight: '600',
    color: '#0A1931',
  },
  styleRowTitleSelected: {
    fontWeight: '700',
    color: '#FFFFFF',
  },
  changeButton: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'flex-start',
    gap: 4,
    marginTop: 8,
    backgroundColor: 'rgba(43,92,233,0.1)',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: 'rgba(43,92,233,0.25)',
  },
  changeButtonText: {
    fontSize: 12,
    fontWeight: '700',
    color: '#2B5CE9',
  },
  styleDropdown: {
    marginTop: 10,
    backgroundColor: '#FFFFFF',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: '#E5E7EB',
    overflow: 'hidden',
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.08,
    shadowRadius: 16,
    elevation: 4,
  },
  styleDropdownItem: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 14,
    paddingVertical: 13,
    borderBottomWidth: 1,
    borderBottomColor: '#F1F5F9',
  },
  styleDropdownIcon: {
    width: 38,
    height: 38,
    borderRadius: 12,
    backgroundColor: '#0A1931',
    alignItems: 'center',
    justifyContent: 'center',
  },
  styleDropdownTitle: {
    fontSize: 14,
    fontWeight: '700',
    color: '#0A1931',
  },
  styleDropdownDesc: {
    fontSize: 12,
    color: '#64748B',
    lineHeight: 16,
    marginTop: 2,
  },
  continueButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    marginTop: 20,
    paddingVertical: 16,
    borderRadius: 26,
    overflow: 'hidden',
  },
  continueButtonText: {
    fontSize: 16,
    fontWeight: '700',
    color: '#FFF',
  },
  recapPill: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: 'rgba(16,185,129,0.08)',
    borderWidth: 1,
    borderColor: 'rgba(16,185,129,0.25)',
    borderRadius: 16,
    paddingHorizontal: 14,
    paddingVertical: 12,
    marginBottom: 18,
  },
  recapLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    flex: 1,
  },
  recapText: {
    fontSize: 13,
    fontWeight: '600',
    color: '#0A1931',
    flex: 1,
  },
  recapEdit: {
    fontSize: 13,
    fontWeight: '700',
    color: '#2B5CE9',
  },
  occasionGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
    marginBottom: 16,
  },
  occasionChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    flexGrow: 1,
    flexBasis: '46%',
    minHeight: 62,
    backgroundColor: '#F4F7FB',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: 'transparent',
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  occasionChipSelected: {
    backgroundColor: '#0A1931',
    borderColor: '#0A1931',
    shadowOpacity: 0.2,
    shadowRadius: 16,
  },
  occasionTileIcon: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: 'rgba(23,58,101,0.08)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  occasionTileIconActive: {
    backgroundColor: 'rgba(255,255,255,0.16)',
  },
  occasionEmoji: {
    fontSize: 16,
  },
  occasionChipText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#0A1931',
    letterSpacing: -0.1,
  },
  occasionChipTextSelected: {
    color: '#FFF',
  },
  occasionQuizDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: '#2B5CE9',
  },
  // Centered inline expander row inside a form group
  moreToggle: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 4,
    paddingVertical: 13,
  },
  // Segmented source control (main-tabs pattern)
  sourceSegment: {
    flexDirection: 'row',
    backgroundColor: '#F1F5FA',
    borderRadius: 99,
    padding: 4,
    gap: 4,
  },
  sourceSegBtn: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingVertical: 12,
    borderRadius: 99,
  },
  sourceSegBtnActive: {
    backgroundColor: '#0A1931',
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: 6 },
    shadowOpacity: 0.22,
    shadowRadius: 12,
    elevation: 4,
  },
  sourceSegText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#0A1931',
  },
  sourceSegTextActive: {
    color: '#FFFFFF',
  },
  moreToggleText: {
    fontSize: 15,
    fontWeight: '600',
    color: '#173A65',
  },
  // Compact occasion dropdown: bold box, 2 quick picks, rest expandable
  occasionBox: {
    backgroundColor: '#FFFFFF',
    borderRadius: 20,
    borderWidth: 2,
    borderColor: '#0A1931',
    padding: 12,
  },
  occasionQuickRow: {
    flexDirection: 'row',
    gap: 10,
  },
  occasionQuickBtn: {
    flex: 1,
    justifyContent: 'center',
  },
  occasionDivider: {
    height: 1,
    backgroundColor: '#F1F5F9',
    marginVertical: 10,
  },
  occasionMoreRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 4,
    paddingVertical: 4,
  },
  occasionMoreLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  occasionMoreText: {
    fontSize: 13,
    fontWeight: '700',
    color: '#2B5CE9',
  },
  occasionMoreSelected: {
    fontSize: 14,
    fontWeight: '700',
    color: '#0A1931',
  },
  occasionExpandedList: {
    marginTop: 6,
    gap: 2,
  },
  occasionRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 9,
    paddingHorizontal: 4,
  },
  occasionActions: {
    flexDirection: 'row',
    gap: 12,
    marginTop: 16,
    alignItems: 'center',
  },
  ghostBackButton: {
    width: 52,
    height: 52,
    borderRadius: 26,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E5E7EB',
    alignItems: 'center',
    justifyContent: 'center',
  },
  generateButton: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
    minHeight: 58,
    paddingVertical: 16,
    borderRadius: 29,
    backgroundColor: '#0A1931',
    shadowColor: '#0A1931',
    shadowOffset: { width: 0, height: 12 },
    shadowOpacity: 0.25,
    shadowRadius: 20,
    elevation: 8,
  },
  generateButtonText: {
    fontSize: 17,
    fontWeight: '700',
    color: '#FFF',
    letterSpacing: -0.2,
  },
  resultsHeader: {
    paddingVertical: 6,
  },
  devPillWrap: {
    paddingHorizontal: 20,
    paddingBottom: 6,
    alignItems: 'center',
  },
  devPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    maxWidth: '100%',
    paddingHorizontal: 11,
    paddingVertical: 4,
    borderRadius: 99,
    backgroundColor: 'rgba(10,25,49,0.05)',
    borderWidth: 1,
    borderColor: 'rgba(10,25,49,0.09)',
  },
  devPillDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: '#64748B',
  },
  devPillDotOk: {
    backgroundColor: '#10B981',
  },
  devPillText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#334155',
    flexShrink: 1,
  },
  devPillDetails: {
    marginTop: 5,
    width: '100%',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
    backgroundColor: 'rgba(255,255,255,0.84)',
    borderWidth: 1,
    borderColor: 'rgba(10,25,49,0.08)',
  },
  lookConceptTitle: {
    fontSize: 18,
    lineHeight: 23,
    fontWeight: '700',
    letterSpacing: -0.3,
    color: '#0A1931',
  },
  feedbackThumbGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  feedbackThumbBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(10,25,49,0.04)',
    borderWidth: 1,
    borderColor: 'transparent',
  },
  feedbackThumbLikeActive: {
    backgroundColor: 'rgba(16,185,129,0.12)',
    borderColor: 'rgba(16,185,129,0.34)',
  },
  feedbackThumbDislikeActive: {
    backgroundColor: 'rgba(10,25,49,0.10)',
    borderColor: 'rgba(10,25,49,0.22)',
  },
  feedbackChipsRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
    marginTop: 9,
    paddingTop: 9,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: 'rgba(10,25,49,0.10)',
  },
  feedbackChip: {
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 99,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: 'rgba(10,25,49,0.14)',
  },
  feedbackChipSelected: {
    backgroundColor: '#0A1931',
    borderColor: '#0A1931',
  },
  feedbackChipText: {
    fontSize: 11.5,
    fontWeight: '600',
    color: '#173A65',
  },
  feedbackChipTextSelected: {
    color: '#FFFFFF',
  },
  swapStatusBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginTop: 0,
    marginBottom: 12,
    paddingHorizontal: 11,
    paddingVertical: 8,
    borderRadius: 12,
    backgroundColor: 'rgba(43,92,233,0.08)',
    borderWidth: 1,
    borderColor: 'rgba(43,92,233,0.18)',
  },
  swapStatusText: {
    flex: 1,
    fontSize: 12,
    fontWeight: '600',
    color: '#0A1931',
  },
  swapUndoBtn: {
    paddingHorizontal: 11,
    paddingVertical: 5,
    borderRadius: 99,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: 'rgba(23,58,101,0.16)',
  },
  swapUndoBtnText: {
    fontSize: 11,
    fontWeight: '700',
    color: '#2B5CE9',
  },
  swapErrorBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    marginTop: 0,
    marginBottom: 12,
    paddingHorizontal: 11,
    paddingVertical: 8,
    borderRadius: 12,
    backgroundColor: '#FEF2F2',
    borderWidth: 1,
    borderColor: 'rgba(185,28,28,0.18)',
  },
  swapErrorText: {
    flex: 1,
    fontSize: 12,
    color: '#991B1B',
  },

  // ── Results screen v2 ─────────────────────────────────────────────
  contextStrip: {
    paddingHorizontal: 20,
    paddingTop: 2,
    paddingBottom: 8,
    alignItems: 'center',
  },
  contextText: {
    fontSize: 12.5,
    fontWeight: '600',
    color: '#475569',
    textAlign: 'center',
    letterSpacing: 0.1,
  },
  partialBanner: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderRadius: 14,
    backgroundColor: '#FFFBEB',
    borderWidth: 1,
    borderColor: 'rgba(180,83,9,0.20)',
  },
  partialBannerText: {
    flex: 1,
    fontSize: 12.5,
    lineHeight: 17,
    color: '#92400E',
    fontWeight: '500',
  },
  lookTitleCol: {
    flex: 1,
    gap: 2,
  },
  lookDirectionText: {
    fontSize: 11.5,
    fontWeight: '500',
    color: '#64748B',
    letterSpacing: 0.1,
  },
  swapBudgetBanner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginBottom: 12,
    paddingHorizontal: 11,
    paddingVertical: 8,
    borderRadius: 12,
    backgroundColor: '#FFFBEB',
    borderWidth: 1,
    borderColor: 'rgba(180,83,9,0.22)',
  },
  swapBudgetText: {
    flex: 1,
    fontSize: 12,
    fontWeight: '600',
    color: '#92400E',
  },
  priceFootnote: {
    fontSize: 11,
    color: '#94A3B8',
    marginTop: 2,
  },
  swapShoesCta: {
    alignSelf: 'flex-start',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    marginTop: 10,
    height: 36,
    paddingHorizontal: 14,
    borderRadius: 12,
    backgroundColor: '#0F1E36',
  },
  swapShoesCtaText: {
    color: '#FFFFFF',
    fontSize: 12.5,
    fontWeight: '700',
  },
  primaryActionPlanned: {
    backgroundColor: '#ECFDF5',
    borderWidth: 1,
    borderColor: 'rgba(5,150,105,0.30)',
  },
  primaryActionTextPlanned: {
    color: '#047857',
  },
  secondaryActionSaved: {
    backgroundColor: '#E6EEF4',
    borderColor: 'rgba(18,47,69,0.28)',
  },
  secondaryActionTextSaved: {
    color: '#122F45',
  },
  resultsFooter: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 2,
  },
  footerPrimary: {
    flex: 1,
    height: 46,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
    paddingHorizontal: 12,
    borderRadius: 15,
    backgroundColor: '#0F1E36',
  },
  footerPrimaryText: {
    color: '#FFFFFF',
    fontSize: 14,
    fontWeight: '700',
  },
  footerSecondary: {
    flex: 1,
    height: 46,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
    paddingHorizontal: 12,
    borderRadius: 15,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.12)',
  },
  footerSecondaryText: {
    color: '#0A1931',
    fontSize: 14,
    fontWeight: '600',
  },
  modalHandle: {
    alignSelf: 'center',
    width: 38,
    height: 4,
    borderRadius: 2,
    backgroundColor: 'rgba(15,23,42,0.18)',
    marginBottom: 14,
    marginTop: -10,
  },
  quickDateRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 12,
  },
  quickDatePill: {
    flex: 1,
    paddingVertical: 9,
    paddingHorizontal: 6,
    borderRadius: 99,
    alignItems: 'center',
    backgroundColor: 'rgba(255,255,255,0.7)',
    borderWidth: 1,
    borderColor: 'rgba(15,23,42,0.10)',
  },
  quickDatePillActive: {
    backgroundColor: '#0F1E36',
    borderColor: '#0F1E36',
  },
  quickDatePillText: {
    fontSize: 12.5,
    fontWeight: '600',
    color: '#0A1931',
  },
  quickDatePillTextActive: {
    color: '#FFFFFF',
  },
  collectionOptionSuggested: {
    borderColor: 'rgba(43,92,233,0.55)',
    borderWidth: 1.5,
  },
  collectionSuggestedMark: {
    position: 'absolute',
    top: 5,
    right: 5,
  },
});

export default AIOutfitGenerator;
