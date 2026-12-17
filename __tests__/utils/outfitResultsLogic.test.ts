import { makeReferenceSnapshot } from '../fixtures/budgetFx';
import {
  CANONICAL_SLOT_RANK,
  sortOutfitItemsForGrid,
  localizedSlotLabel,
  formatLocalizedPlanningDate,
  outfitComboKey,
  buildSwapExcludedIds,
  resolveOutfitSwapSourceMode,
  isSafeHttpUrl,
  formatMerchantHost,
  checkSwappedOutfitBudget,
  filterDislikeFeedbackChips,
  resolvePartialDeckNotice,
  hasAnyOfferCaveat,
  normalizeEditorialTitle,
} from '../../src/utils/outfitResultsLogic';
import { outfitConceptDisplayTitle } from '../../src/services/stylingCopy';

const en = require('../../i18n/locales/en.json');
const ru = require('../../i18n/locales/ru.json');
const uz = require('../../i18n/locales/uz.json');

describe('CANONICAL_SLOT_RANK and sortOutfitItemsForGrid', () => {
  it('defines canonical ranks for all six slots', () => {
    expect(CANONICAL_SLOT_RANK).toEqual({
      top: 0,
      outerwear: 1,
      dress: 1,
      bottom: 2,
      shoes: 3,
      accessory: 4,
    });
  });

  it('sorts items into canonical grid order without mutating input and preserves dress/accessory', () => {
    const input = [
      { id: 'acc-1', macroCategory: 'accessory' },
      { id: 'shoe-1', macroCategory: 'shoes' },
      { id: 'bot-1', macroCategory: 'lower_body' },
      { id: 'dress-1', macroCategory: 'dress' },
      { id: 'outer-1', macroCategory: 'outerwear' },
      { id: 'top-1', macroCategory: 'upper_body' },
      { id: 'unk-1', macroCategory: 'mystery' },
    ];
    const snapshot = [...input];

    const sorted = sortOutfitItemsForGrid(input);

    expect(input).toEqual(snapshot);
    expect(sorted).not.toBe(input);
    expect(sorted.map((x) => x.id)).toEqual([
      'top-1',
      'dress-1',
      'outer-1',
      'bot-1',
      'shoe-1',
      'acc-1',
      'unk-1',
    ]);
  });

  it('falls back to type when macroCategory is absent and keeps stable order for equal rank', () => {
    const input = [
      { id: 'unk-a', type: 'baggage' },
      { id: 'acc-a', type: 'accessories' },
      { id: 'unk-b', type: 'other' },
      { id: 'shoe-a', type: 'footwear' },
    ];
    expect(sortOutfitItemsForGrid(input).map((x) => x.id)).toEqual([
      'shoe-a',
      'acc-a',
      'unk-a',
      'unk-b',
    ]);
    expect(sortOutfitItemsForGrid([])).toEqual([]);
  });
});

describe('localizedSlotLabel', () => {
  it('routes every canonical slot and unknown fallback to expected translation keys', () => {
    const t = jest.fn((key: string, opts?: any) =>
      opts?.defaultValue ? `${key}:${opts.defaultValue}` : key,
    );

    expect(localizedSlotLabel('top', t)).toBe('calendar.top');
    expect(localizedSlotLabel('outerwear', t)).toBe('calendar.layer');
    expect(localizedSlotLabel('bottom', t)).toBe('calendar.bottom');
    expect(localizedSlotLabel('shoes', t)).toBe('calendar.shoes');
    expect(localizedSlotLabel('accessory', t)).toBe('outfitMaker.slotAccessory:Accessory');
    expect(localizedSlotLabel('dress', t)).toBe('outfitMaker.slotDress:One-Piece');
    expect(localizedSlotLabel('other', t)).toBe('common.item:Item');
  });
});

describe('formatLocalizedPlanningDate', () => {
  const sampleDate = new Date(2026, 5, 15, 12, 0, 0); // Mon, Jun 15, 2026

  it('formats English and Russian dates with capitalized first character', () => {
    const enStr = formatLocalizedPlanningDate(sampleDate, 'en-US');
    const ruStr = formatLocalizedPlanningDate(sampleDate, 'ru-RU');
    expect(enStr.charAt(0)).toBe(enStr.charAt(0).toUpperCase());
    expect(enStr).toMatch(/15/);
    expect(ruStr.charAt(0)).toBe(ruStr.charAt(0).toUpperCase());
    expect(ruStr).toMatch(/15/);
  });

  it('uses Uzbek weekday/month fallback map when toLocaleDateString returns English or ISO', () => {
    const spy = jest.spyOn(Date.prototype, 'toLocaleDateString').mockImplementation(function (
      this: Date,
      locale?: any,
    ) {
      if (locale === 'uz-UZ') return 'Mon, Jun 15';
      return 'Mon, Jun 15';
    });

    expect(formatLocalizedPlanningDate(sampleDate, 'uz')).toBe('Dush, 15-iyun');

    spy.mockImplementation((locale?: any) => (locale === 'uz-UZ' ? '2026-06-15' : 'Mon, Jun 15'));
    expect(formatLocalizedPlanningDate(sampleDate, 'uz-UZ')).toBe('Dush, 15-iyun');

    spy.mockImplementation((locale?: any) => {
      if (locale === 'uz-UZ') throw new Error('unsupported locale');
      return 'Mon, Jun 15';
    });
    expect(formatLocalizedPlanningDate(sampleDate, 'uz')).toBe('Dush, 15-iyun');

    spy.mockRestore();
  });

  it('returns empty string for invalid dates', () => {
    expect(formatLocalizedPlanningDate(new Date('invalid'), 'en')).toBe('');
  });
});

describe('outfitComboKey', () => {
  it('produces sorted pipe-joined unique IDs with image fallback', () => {
    expect(
      outfitComboKey([
        { id: ' b ' },
        { id: 'a' },
        { id: 'a' },
        { image: 'https://img/c.jpg' },
        { imageUrl: 'https://img/d.jpg' },
        {},
      ]),
    ).toBe('a|b|https://img/c.jpg|https://img/d.jpg');
    expect(outfitComboKey([])).toBe('');
  });
});

describe('buildSwapExcludedIds', () => {
  it('collects deduped IDs, skips currentOutfitId siblings, excludes lockedItemId, and caps at 40', () => {
    const prior = Array.from({ length: 35 }, (_, i) => ` prior-${i} `);
    const siblings = [
      { id: 'outfit-1', items: [{ id: 'should-skip-1' }] },
      {
        id: 'outfit-2',
        items: [
          { id: 'sib-1' },
          { id: 'locked-1' },
          { id: 'sib-2' },
          { id: 'sib-3' },
          { id: 'sib-4' },
          { id: 'sib-5' },
          { id: 'sib-6' },
        ],
      },
    ];

    const result = buildSwapExcludedIds({
      priorExcluded: [...prior, 'locked-1', 'prior-0', '   '],
      currentItemId: ' cur-1 ',
      outfitItems: [{ id: 'cur-1' }, { id: 'outfit-item-1' }, { id: 'locked-1' }],
      siblingOutfits: siblings,
      currentOutfitId: 'outfit-1',
      lockedItemId: 'locked-1',
    });

    expect(result).not.toContain('locked-1');
    expect(result).not.toContain('should-skip-1');
    expect(result).toContain('cur-1');
    expect(result).toContain('outfit-item-1');
    expect(result).toContain('sib-1');
    expect(result.length).toBe(40);
    expect(new Set(result).size).toBe(40);
  });
});

describe('resolveOutfitSwapSourceMode', () => {
  it('detects wardrobe, catalog, and mixed provenance from items before fallback', () => {
    expect(
      resolveOutfitSwapSourceMode(
        [{ isWardrobe: true, isShopItem: false }, { isWardrobe: true }],
        'shop',
      ),
    ).toBe('wardrobe');

    expect(
      resolveOutfitSwapSourceMode(
        [{ isShopItem: true }, { isWardrobe: false }],
        'wardrobe',
      ),
    ).toBe('catalog');

    expect(
      resolveOutfitSwapSourceMode(
        [{ isWardrobe: true }, { isShopItem: true }],
        'wardrobe',
      ),
    ).toBe('mixed');

    expect(resolveOutfitSwapSourceMode([], 'wardrobe')).toBe('wardrobe');
    expect(resolveOutfitSwapSourceMode([], 'shop', 'anchor-1')).toBe('mixed');
    expect(resolveOutfitSwapSourceMode([], 'shop')).toBe('catalog');
  });
});

describe('isSafeHttpUrl and formatMerchantHost', () => {
  it('validates http/https URLs strictly', () => {
    expect(isSafeHttpUrl('https://www.zara.com/us/en/shirt.html')).toBe(true);
    expect(isSafeHttpUrl('http://example.com/p/1')).toBe(true);
    expect(isSafeHttpUrl('javascript:alert(1)')).toBe(false);
    expect(isSafeHttpUrl('ftp://example.com/a')).toBe(false);
    expect(isSafeHttpUrl('/relative/path')).toBe(false);
    expect(isSafeHttpUrl('')).toBe(false);
    expect(isSafeHttpUrl(null)).toBe(false);
  });

  it('strips www. for merchant hosts and rejects google search fallback URLs', () => {
    expect(formatMerchantHost('https://www.massimodutti.com/item')).toBe('massimodutti.com');
    expect(formatMerchantHost('https://shop.mango.com/item')).toBe('shop.mango.com');
    expect(formatMerchantHost('https://www.google.com/search?tbm=shop&q=navy+blazer')).toBeNull();
    expect(formatMerchantHost('https://google.com/search?q=loafer')).toBeNull();
    expect(formatMerchantHost('not-a-url')).toBeNull();
  });
});

describe('checkSwappedOutfitBudget', () => {
  it('checks same-currency budgets and ignores owned wardrobe items', () => {
    const items = [
      { id: 'w-1', isWardrobe: true, price: 500, currency: 'USD' },
      { id: 'shop_1', isShopItem: true, price: 80, currency: 'USD' },
      { id: 'shop_2', isShopItem: true, price: 50, currency: 'USD' },
    ];
    expect(
      checkSwappedOutfitBudget({
        items,
        budget: { amount: 130, currency: 'USD' },
      }),
    ).toEqual({ overBudget: false });

    expect(
      checkSwappedOutfitBudget({
        items,
        budget: { amount: 120, currency: 'USD' },
      }),
    ).toEqual({
      overBudget: true,
      spendLabel: '$130',
      capLabel: '$120',
    });
  });

  it('converts cross-currency spend when valid CBU rates exist, and returns overBudget: false without FX', () => {
    const freshSnapshot = makeReferenceSnapshot(Date.now());
    const items = [
      { id: 'shop_1', isShopItem: true, price: 100, currency: 'USD' },
    ];

    // Without FX snapshot, never fabricates rates.
    expect(
      checkSwappedOutfitBudget({
        items,
        budget: { amount: 1_000_000, currency: 'UZS' },
        displayRates: null,
      }),
    ).toEqual({ overBudget: false });

    // With fresh CBU snapshot (100 USD ≈ 1,204,472 UZS > 1,000,000 UZS).
    const res = checkSwappedOutfitBudget({
      items,
      budget: { amount: 1_000_000, currency: 'UZS' },
      displayRates: freshSnapshot,
    });
    expect(res.overBudget).toBe(true);
    expect(res.spendLabel).toContain('UZS');
    expect(res.capLabel).toBe('1 000 000 UZS');
  });
});

describe('filterDislikeFeedbackChips', () => {
  const chips = [
    { id: 'wrong_shoes' },
    { id: 'wrong_color' },
    { id: 'over_budget' },
  ];

  it('removes over_budget when all items are owned wardrobe pieces', () => {
    expect(
      filterDislikeFeedbackChips(chips, [
        { isWardrobe: true, isShopItem: false },
        { isWardrobe: true },
      ]).map((c) => c.id),
    ).toEqual(['wrong_shoes', 'wrong_color']);
  });

  it('keeps over_budget when any item is from shop or items list is empty', () => {
    expect(
      filterDislikeFeedbackChips(chips, [
        { isWardrobe: true },
        { isShopItem: true },
      ]).map((c) => c.id),
    ).toEqual(['wrong_shoes', 'wrong_color', 'over_budget']);
    expect(filterDislikeFeedbackChips(chips, []).map((c) => c.id)).toEqual([
      'wrong_shoes',
      'wrong_color',
      'over_budget',
    ]);
  });
});

describe('resolvePartialDeckNotice', () => {
  const t = (key: string, opts?: any) =>
    opts?.count !== undefined ? `${key}:${opts.count}` : key;

  it('returns null when deck has 0 or >= 3 outfits', () => {
    expect(
      resolvePartialDeckNotice({
        outfitsCount: 3,
        curatedPartial: true,
        verifiedPartial: true,
        inventoryReason: 'distinct_editorial_inventory_limited',
        t,
      }),
    ).toBeNull();
    expect(
      resolvePartialDeckNotice({
        outfitsCount: 0,
        curatedPartial: true,
        verifiedPartial: false,
        t,
      }),
    ).toBeNull();
  });

  it('resolves curatedPartial, verifiedPartial, and distinctInventoryLimited in priority order', () => {
    expect(
      resolvePartialDeckNotice({
        outfitsCount: 2,
        curatedPartial: true,
        verifiedPartial: true,
        inventoryReason: 'distinct_editorial_inventory_limited',
        t,
      }),
    ).toBe('outfitMaker.aiCuratedPartial:2');

    expect(
      resolvePartialDeckNotice({
        outfitsCount: 1,
        curatedPartial: false,
        verifiedPartial: true,
        inventoryReason: 'distinct_editorial_inventory_limited',
        t,
      }),
    ).toBe('outfitMaker.visualApprovedPartial:1');

    expect(
      resolvePartialDeckNotice({
        outfitsCount: 2,
        curatedPartial: false,
        verifiedPartial: false,
        inventoryReason: 'distinct_editorial_inventory_limited',
        t,
      }),
    ).toBe('outfitMaker.distinctInventoryLimited');

    expect(
      resolvePartialDeckNotice({
        outfitsCount: 2,
        curatedPartial: false,
        verifiedPartial: false,
        inventoryReason: null,
        t,
      }),
    ).toBeNull();
  });
});

describe('hasAnyOfferCaveat', () => {
  it('returns true only when at least one shop item has a price or availability caveat', () => {
    expect(
      hasAnyOfferCaveat([
        { isWardrobe: true, priceFreshness: 'stale' },
        { isWardrobe: false, offerVerification: { sizeStockStatus: 'in_stock', limitations: [] } },
      ]),
    ).toBe(false);

    expect(
      hasAnyOfferCaveat([
        { isWardrobe: true },
        { isWardrobe: false, offerVerification: { sizeStockStatus: 'unverified' } },
      ]),
    ).toBe(true);

    expect(
      hasAnyOfferCaveat([{ isShopItem: true, priceFreshness: 'stale' }]),
    ).toBe(true);
  });
});

describe('normalizeEditorialTitle and Russian title normalization', () => {
  it('normalizes legacy Russian separates titles and preserves all others', () => {
    expect(normalizeEditorialTitle('Чистые комплекты')).toBe('Лаконичный комплект');
    expect(normalizeEditorialTitle('Мягкие комплекты')).toBe('Мягкий комплект');
    expect(normalizeEditorialTitle('Фактурные комплекты')).toBe('Фактурный комплект');
    expect(normalizeEditorialTitle('Чистые комплекты · Вариант 2')).toBe(
      'Лаконичный комплект · Вариант 2',
    );
    expect(normalizeEditorialTitle('Отточенный айви')).toBe('Отточенный айви');
    expect(normalizeEditorialTitle('Refined Ivy')).toBe('Refined Ivy');
  });

  it('normalizes Stylist 6 server-supplied legacy Russian titles in outfitConceptDisplayTitle', () => {
    expect(
      outfitConceptDisplayTitle('unlayered-separates-1', 'Чистые комплекты', 'stylist-6-cloud-v1'),
    ).toBe('Лаконичный комплект');
    expect(
      outfitConceptDisplayTitle('unlayered-separates-2', 'Мягкие комплекты', 'stylist-6-dev'),
    ).toBe('Мягкий комплект');
  });
});

describe('i18n outfitMaker keys parity', () => {
  const newKeys = [
    'viewProductAtStoreShort',
    'inCloset',
    'looksCount',
    'savedShort',
    'plannedShort',
    'calendarShort',
    'saveShort',
    'stylistNotesToggle',
    'colorStoryLabel',
    'silhouetteLabel',
    'tipsLabel',
    'storeAvailabilityHint',
    'itemDetailsTitle',
    'originalListingPrice',
    'approxLocalPrice',
    'swapThisPiece',
    'swapOverBudgetNote',
    'swapWrongShoesCta',
    'generateNewLooks',
    'adjustPreferences',
    'today',
    'tomorrow',
    'inTwoDays',
    'alreadySavedTitle',
    'alreadySavedBody',
    'saveAnotherCollection',
    'lockedAnchorHint',
    'dismiss',
  ];

  it('defines all new UI copy keys in en, ru, and uz while preserving viewProductAtStore', () => {
    expect(en.outfitMaker.viewProductAtStore).toBe('Check at store');
    expect(ru.outfitMaker.viewProductAtStore).toBe('Проверить в магазине');
    expect(uz.outfitMaker.viewProductAtStore).toBe('Do‘konda tekshirish');

    for (const key of newKeys) {
      expect(typeof en.outfitMaker[key]).toBe('string');
      expect(en.outfitMaker[key].length).toBeGreaterThan(0);
      expect(typeof ru.outfitMaker[key]).toBe('string');
      expect(ru.outfitMaker[key].length).toBeGreaterThan(0);
      expect(typeof uz.outfitMaker[key]).toBe('string');
      expect(uz.outfitMaker[key].length).toBeGreaterThan(0);
    }
  });
});
