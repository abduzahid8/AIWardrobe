import { canonicalizeMacroCategory } from './categoryMapper';
import { outfitShopSpend, formatMoney, type ParsedBudget } from './outfitBudget';
import {
  budgetFxContext,
  fitsBudgetAmount,
  type BudgetFxSnapshot,
} from '../domain/budgetFx';
import { offerCaveatLabel } from '../services/stylingCopy';

export const CANONICAL_SLOT_RANK: Record<string, number> = {
  top: 0,
  outerwear: 1,
  dress: 1,
  bottom: 2,
  shoes: 3,
  accessory: 4,
};

function resolveGridSlot(item: { macroCategory?: string; type?: string } | null | undefined): string {
  const raw = String(item?.macroCategory || item?.type || '').trim().toLowerCase();
  if (raw === 'accessory' || raw === 'accessories') return 'accessory';
  if (raw === 'dress' || raw === 'dresses') return 'dress';
  return canonicalizeMacroCategory(item?.macroCategory || item?.type || '');
}

/** Pure, non-mutating stable sort placing outfit items in canonical grid order. */
export function sortOutfitItemsForGrid<T extends { macroCategory?: string; type?: string }>(
  items: readonly T[],
): T[] {
  if (!Array.isArray(items) || items.length === 0) return [];
  return items
    .map((item, idx) => ({
      item,
      idx,
      rank: CANONICAL_SLOT_RANK[resolveGridSlot(item)] ?? 5,
    }))
    .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
    .map((entry) => entry.item);
}

/** Localized display label for a garment slot key. */
export function localizedSlotLabel(
  slot: string,
  t: (key: string, opts?: any) => string,
): string {
  const normalized = String(slot || '').trim().toLowerCase();
  switch (normalized) {
    case 'top':
      return t('calendar.top');
    case 'outerwear':
      return t('calendar.layer');
    case 'bottom':
      return t('calendar.bottom');
    case 'shoes':
      return t('calendar.shoes');
    case 'accessory':
      return t('outfitMaker.slotAccessory', { defaultValue: 'Accessory' });
    case 'dress':
      return t('outfitMaker.slotDress', { defaultValue: 'One-Piece' });
    default:
      return t('common.item', { defaultValue: 'Item' });
  }
}

const UZ_WEEKDAYS = ['Yak', 'Dush', 'Sesh', 'Chor', 'Pay', 'Jum', 'Shan'] as const;
const UZ_MONTHS = [
  'yan',
  'fev',
  'mar',
  'apr',
  'may',
  'iyun',
  'iyul',
  'avg',
  'sen',
  'okt',
  'noy',
  'dek',
] as const;

function capitalizeFirst(value: string): string {
  return value ? value.charAt(0).toUpperCase() + value.slice(1) : value;
}

/**
 * Format a planning date for the active UI language, with a deterministic
 * Uzbek short weekday/month fallback when Hermes/Node lacks `uz-UZ` ICU data.
 */
export function formatLocalizedPlanningDate(date: Date, language?: string): string {
  if (!(date instanceof Date) || Number.isNaN(date.getTime())) return '';
  const lang = String(language || 'en').trim().toLowerCase();
  const opts: Intl.DateTimeFormatOptions = {
    weekday: 'short',
    month: 'short',
    day: 'numeric',
  };

  if (lang.startsWith('ru')) {
    try {
      const formatted = date.toLocaleDateString('ru-RU', opts);
      if (formatted) return capitalizeFirst(formatted);
    } catch {
      // Fall through to English fallback below
    }
  }

  if (lang.startsWith('uz')) {
    const fallbackUz = `${UZ_WEEKDAYS[date.getDay()]}, ${date.getDate()}-${UZ_MONTHS[date.getMonth()]}`;
    try {
      const uzFormatted = date.toLocaleDateString('uz-UZ', opts);
      let enFormatted = '';
      try {
        enFormatted = date.toLocaleDateString('en-US', opts);
      } catch {
        enFormatted = '';
      }
      const looksIsoOrNumeric =
        /^\d{4}-\d{2}-\d{2}/.test(uzFormatted) || /^\d{1,2}[\/.-]\d{1,2}[\/.-]\d{2,4}/.test(uzFormatted);
      const looksEnglish =
        (enFormatted && uzFormatted === enFormatted) ||
        /\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun|Jan|Feb|Jun|Jul|Aug|Oct|Dec)\b/i.test(uzFormatted);
      const hasUzWeekday = /\b(Yak|Dush|Sesh|Chor|Pay|Jum|Shan)\b/i.test(uzFormatted);

      if (!uzFormatted || looksIsoOrNumeric || looksEnglish || !hasUzWeekday) {
        return capitalizeFirst(fallbackUz);
      }
      return capitalizeFirst(uzFormatted);
    } catch {
      return capitalizeFirst(fallbackUz);
    }
  }

  try {
    return capitalizeFirst(date.toLocaleDateString('en-US', opts));
  } catch {
    return date.toDateString();
  }
}

/** Canonical deduplicated combo key matching `wardrobeOutfitsSlice.ts`. */
export function outfitComboKey(
  items: ReadonlyArray<{ id?: string; image?: string; imageUrl?: string }>,
): string {
  if (!Array.isArray(items) || items.length === 0) return '';
  const seen = new Set<string>();
  for (const item of items) {
    const rawId =
      typeof item?.id === 'string'
        ? item.id.trim()
        : item?.id != null
          ? String(item.id).trim()
          : '';
    const fallback =
      typeof item?.image === 'string' && item.image.trim()
        ? item.image.trim()
        : typeof item?.imageUrl === 'string'
          ? item.imageUrl.trim()
          : '';
    const key = rawId || fallback;
    if (key) seen.add(key);
  }
  return [...seen].sort().join('|');
}

/** Build a bounded (max 40) deduplicated exclusion list for slot swaps. */
export function buildSwapExcludedIds(args: {
  currentItemId?: string;
  outfitItems?: ReadonlyArray<{ id?: string }>;
  siblingOutfits?: ReadonlyArray<{ id?: string; items?: ReadonlyArray<{ id?: string }> }>;
  currentOutfitId?: string;
  priorExcluded?: readonly string[];
  lockedItemId?: string;
}): string[] {
  const locked =
    typeof args.lockedItemId === 'string'
      ? args.lockedItemId.trim()
      : args.lockedItemId != null
        ? String(args.lockedItemId).trim()
        : '';
  const currentOutfitId =
    typeof args.currentOutfitId === 'string' ? args.currentOutfitId.trim() : '';

  const seen = new Set<string>();
  const excluded: string[] = [];

  const add = (raw?: string | null) => {
    if (excluded.length >= 40) return;
    const id = typeof raw === 'string' ? raw.trim() : raw != null ? String(raw).trim() : '';
    if (!id || (locked && id === locked) || seen.has(id)) return;
    seen.add(id);
    excluded.push(id);
  };

  for (const id of args.priorExcluded || []) add(id);
  add(args.currentItemId);
  for (const item of args.outfitItems || []) add(item?.id);
  for (const outfit of args.siblingOutfits || []) {
    if (currentOutfitId && String(outfit?.id || '').trim() === currentOutfitId) continue;
    for (const item of outfit?.items || []) add(item?.id);
  }

  return excluded;
}

/** Derive swap sourceMode from actual outfit item provenance before falling back. */
export function resolveOutfitSwapSourceMode(
  items: ReadonlyArray<{ isWardrobe?: boolean; isShopItem?: boolean }>,
  fallbackSource: string,
  baseItemId?: string,
): 'wardrobe' | 'catalog' | 'mixed' {
  let hasWardrobe = false;
  let hasShop = false;

  for (const item of items || []) {
    if (!item) continue;
    const isShop = item.isShopItem === true || item.isWardrobe === false;
    const isWardrobe = !isShop && (item.isWardrobe === true || item.isShopItem === false);
    if (isShop) hasShop = true;
    if (isWardrobe) hasWardrobe = true;
  }

  if (hasWardrobe && hasShop) return 'mixed';
  if (hasWardrobe) return 'wardrobe';
  if (hasShop) return 'catalog';

  const normalizedFallback = String(fallbackSource || '').trim().toLowerCase();
  if (normalizedFallback === 'wardrobe') return 'wardrobe';
  if (normalizedFallback === 'mixed' || Boolean(baseItemId)) return 'mixed';
  return 'catalog';
}

/** True only for syntactically valid http:// or https:// URLs with a hostname. */
export function isSafeHttpUrl(url?: string | null): boolean {
  if (typeof url !== 'string') return false;
  const trimmed = url.trim();
  if (!trimmed || !/^https?:\/\//i.test(trimmed)) return false;
  try {
    const parsed = new URL(trimmed);
    return (parsed.protocol === 'http:' || parsed.protocol === 'https:') && Boolean(parsed.hostname);
  } catch {
    return false;
  }
}

/**
 * Clean merchant hostname without `www.`, returning `null` for invalid URLs or
 * Google search fallback URLs.
 */
export function formatMerchantHost(url?: string | null): string | null {
  if (!isSafeHttpUrl(url)) return null;
  try {
    const parsed = new URL(url!.trim());
    const host = parsed.hostname.toLowerCase().replace(/^www\./, '');
    if (!host) return null;
    if (host === 'google.com' || host.endsWith('.google.com') || /^google\.[a-z.]{2,}$/i.test(host)) {
      return null;
    }
    return host;
  } catch {
    return null;
  }
}

/**
 * Check whether a swapped outfit still fits the user's budget using real FX
 * rates when cross-currency conversion is required; never fabricates FX.
 */
export function checkSwappedOutfitBudget(args: {
  items: ReadonlyArray<any>;
  catalog?: any[];
  budget?: ParsedBudget | null;
  displayRates?: BudgetFxSnapshot | null;
}): { overBudget: boolean; spendLabel?: string; capLabel?: string } {
  const { items, catalog, budget, displayRates } = args;
  if (!budget || !Number.isFinite(budget.amount) || budget.amount < 0) {
    return { overBudget: false };
  }
  const capCurrency = String(budget.currency || '').trim().toUpperCase();
  if (!capCurrency) return { overBudget: false };

  let fx = budget.fx;
  if (!fx && displayRates) {
    try {
      fx = budgetFxContext(displayRates);
    } catch {
      fx = undefined;
    }
  }

  let spend: number;
  try {
    spend = outfitShopSpend(Array.isArray(items) ? [...items] : [], catalog, capCurrency, fx);
  } catch {
    return { overBudget: false };
  }

  if (!Number.isFinite(spend)) {
    return { overBudget: false };
  }

  if (fitsBudgetAmount(spend, budget.amount)) {
    return { overBudget: false };
  }

  return {
    overBudget: true,
    spendLabel: formatMoney(spend, capCurrency),
    capLabel: formatMoney(budget.amount, capCurrency),
  };
}

/** Remove the `over_budget` dislike chip when every piece in the look is owned. */
export function filterDislikeFeedbackChips<T extends { id: string }>(
  chips: readonly T[],
  items: ReadonlyArray<{ isWardrobe?: boolean; isShopItem?: boolean }>,
): T[] {
  if (!Array.isArray(chips)) return [];
  const allOwned =
    Array.isArray(items) &&
    items.length > 0 &&
    items.every((item) => Boolean(item) && item.isShopItem !== true && item.isWardrobe !== false);
  return allOwned ? chips.filter((chip) => chip.id !== 'over_budget') : [...chips];
}

/** Resolve truthful partial-deck notice copy for 1–2 card decks. */
export function resolvePartialDeckNotice(args: {
  outfitsCount: number;
  curatedPartial: boolean;
  verifiedPartial: boolean;
  inventoryReason?: string | null;
  t: (key: string, opts?: any) => string;
}): string | null {
  const { outfitsCount, curatedPartial, verifiedPartial, inventoryReason, t } = args;
  if (!Number.isFinite(outfitsCount) || outfitsCount >= 3 || outfitsCount <= 0) {
    return null;
  }
  if (curatedPartial) {
    return t('outfitMaker.aiCuratedPartial', { count: outfitsCount });
  }
  if (verifiedPartial) {
    return t('outfitMaker.visualApprovedPartial', { count: outfitsCount });
  }
  if (inventoryReason === 'distinct_editorial_inventory_limited') {
    return t('outfitMaker.distinctInventoryLimited');
  }
  return null;
}

/** True when any item in the outfit carries a store price/availability caveat. */
export function hasAnyOfferCaveat(items: ReadonlyArray<any>): boolean {
  if (!Array.isArray(items) || items.length === 0) return false;
  return items.some((item) => offerCaveatLabel(item) !== null);
}

const EDITORIAL_TITLE_REWRITES: Record<string, string> = {
  'Чистые комплекты': 'Лаконичный комплект',
  'Мягкие комплекты': 'Мягкий комплект',
  'Фактурные комплекты': 'Фактурный комплект',
};

/** Normalize legacy Russian separates titles while preserving all other titles. */
export function normalizeEditorialTitle(title: string): string {
  if (typeof title !== 'string') return '';
  const trimmed = title.trim();
  if (EDITORIAL_TITLE_REWRITES[trimmed]) {
    return EDITORIAL_TITLE_REWRITES[trimmed];
  }
  for (const [legacy, replacement] of Object.entries(EDITORIAL_TITLE_REWRITES)) {
    if (trimmed.startsWith(`${legacy} · `)) {
      return `${replacement}${trimmed.slice(legacy.length)}`;
    }
  }
  return title;
}
