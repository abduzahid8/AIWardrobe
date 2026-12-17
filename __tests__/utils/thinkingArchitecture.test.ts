import {
  ATELIER_STAGE_THEMES,
  buildContextRibbon,
  buildRunwayRows,
  buildStage2Lookboards,
  extractResolvedOutfitPreviews,
  formatPoolLabel,
  isVisualCriticStage,
  resolveAnchorSlot,
  resolveAtelierTimings,
  resolveMakerScreenPhase,
  resolveStagePreviewPhotos,
  resolveStylePaletteSwatches,
} from '../../src/utils/thinkingArchitecture';

describe('thinkingArchitecture', () => {
  describe('resolveAtelierTimings', () => {
    it('returns fast audit timings for stylist5 and full 3-stage timings for Stylist 6', () => {
      expect(resolveAtelierTimings('stylist5')).toEqual({
        toStage2Ms: 2600,
        swapOffsetMs: null,
        toStage3Ms: 5600,
        revealHoldMs: 1050,
        editorFocusCycleMs: 2800,
      });

      expect(resolveAtelierTimings('stylist6cloud')).toEqual({
        toStage2Ms: 11000,
        swapOffsetMs: 5200,
        toStage3Ms: 25000,
        revealHoldMs: 1050,
        editorFocusCycleMs: 3600,
      });
      expect(resolveAtelierTimings(undefined)).toEqual(resolveAtelierTimings('stylist6cloud'));
    });
  });

  describe('isVisualCriticStage', () => {
    it('enables Visual Critic only when engine !== stylist5 and nvidiaVisual === true', () => {
      expect(isVisualCriticStage('stylist6cloud', true)).toBe(true);
      expect(isVisualCriticStage(undefined, true)).toBe(true);
      expect(isVisualCriticStage('stylist6cloud', false)).toBe(false);
      expect(isVisualCriticStage('stylist6cloud', undefined)).toBe(false);
      expect(isVisualCriticStage('stylist5', true)).toBe(false);
      expect(isVisualCriticStage('stylist5', false)).toBe(false);
    });
  });

  describe('resolveStylePaletteSwatches', () => {
    it('maps English, Russian, and default style names to 4 editorial swatches', () => {
      expect(resolveStylePaletteSwatches('Old Money')).toEqual(['#F5EFE6', '#C6A378', '#152C4E', '#3E2723']);
      expect(resolveStylePaletteSwatches('Олд Мани')).toEqual(['#F5EFE6', '#C6A378', '#152C4E', '#3E2723']);

      expect(resolveStylePaletteSwatches('Minimalism')).toEqual(['#F3F1EC', '#94A3B8', '#1E3A5F', '#111827']);
      expect(resolveStylePaletteSwatches('Минимализм')).toEqual(['#F3F1EC', '#94A3B8', '#1E3A5F', '#111827']);

      expect(resolveStylePaletteSwatches('Classic')).toEqual(['#F8FAFC', '#64748B', '#0F172A', '#7C4A27']);
      expect(resolveStylePaletteSwatches('Классика')).toEqual(['#F8FAFC', '#64748B', '#0F172A', '#7C4A27']);

      expect(resolveStylePaletteSwatches('Streetwear')).toEqual(['#F4F4F5', '#526047', '#27272A', '#3B82F6']);
      expect(resolveStylePaletteSwatches('Стритвир')).toEqual(['#F4F4F5', '#526047', '#27272A', '#3B82F6']);

      expect(resolveStylePaletteSwatches('Smart Casual')).toEqual(['#F1F5F9', '#6B8CAE', '#263850', '#8C6239']);
      expect(resolveStylePaletteSwatches('Кэжуал')).toEqual(['#F1F5F9', '#6B8CAE', '#263850', '#8C6239']);

      // Uzbek / unknown style names resolve cleanly to the default luxury editorial swatches
      expect(resolveStylePaletteSwatches('Zamonaviy')).toEqual(['#F5F0E8', '#93A8C8', '#1A2D4F', '#C9A96E']);
      expect(resolveStylePaletteSwatches(undefined)).toEqual(['#F5F0E8', '#93A8C8', '#1A2D4F', '#C9A96E']);
    });
  });

  describe('resolveAnchorSlot', () => {
    it('returns null for missing or invalid URIs', () => {
      expect(resolveAnchorSlot(null)).toBeNull();
      expect(resolveAnchorSlot(undefined)).toBeNull();
      expect(resolveAnchorSlot({ image: '' })).toBeNull();
      expect(resolveAnchorSlot({ image: '/relative/local.jpg', name: 'Jacket' })).toBeNull();
    });

    it('resolves top, outerwear, bottom, and shoes slots including plural forms', () => {
      expect(resolveAnchorSlot({ image: 'https://cdn.example.com/a.jpg', macroCategory: 'top' })).toEqual({
        slot: 'top',
        image: 'https://cdn.example.com/a.jpg',
      });
      expect(resolveAnchorSlot({ image: 'https://cdn.example.com/b.jpg', name: 'Wool blazers' })).toEqual({
        slot: 'outerwear',
        image: 'https://cdn.example.com/b.jpg',
      });
      expect(resolveAnchorSlot({ image: 'https://cdn.example.com/c.jpg', name: 'Pleated trousers' })).toEqual({
        slot: 'bottom',
        image: 'https://cdn.example.com/c.jpg',
      });
      expect(resolveAnchorSlot({ image: 'https://cdn.example.com/d.jpg', name: 'Suede loafers' })).toEqual({
        slot: 'shoes',
        image: 'https://cdn.example.com/d.jpg',
      });
      expect(resolveAnchorSlot({ image: 'https://cdn.example.com/e.jpg', name: 'Unknown item' })).toEqual({
        slot: 'top',
        image: 'https://cdn.example.com/e.jpg',
      });
    });
  });

  describe('extractResolvedOutfitPreviews', () => {
    it('returns [] for empty/missing inputs without fabricating items', () => {
      expect(extractResolvedOutfitPreviews(null)).toEqual([]);
      expect(extractResolvedOutfitPreviews(undefined)).toEqual([]);
      expect(extractResolvedOutfitPreviews([])).toEqual([]);
    });

    it('extracts up to 3 looks, up to 4 deduplicated valid items ordered [top, outerwear, bottom, shoes], and drops empty looks', () => {
      const previews = extractResolvedOutfitPreviews([
        {
          id: 'empty-look',
          title: 'Invalid Look',
          items: [
            { id: 'bad-1', image: '/relative.jpg', type: 'shirt' },
            { id: 'bad-2', image: '   ', type: 'shoes' },
          ],
        },
        {
          id: 'look-1',
          concept: { title: 'Editorial Tailoring' },
          items: [
            { id: 's1', image: 'https://cdn.example.com/shoes.jpg', type: 'loafers' },
            { id: 'b1', image: 'https://cdn.example.com/pants.jpg', type: 'trousers' },
            { id: 'dup', image: 'https://cdn.example.com/pants.jpg', type: 'trousers' },
            { id: 'o1', image: 'https://cdn.example.com/blazer.jpg', type: 'blazers' },
            { id: 't1', imageUrl: 'https://cdn.example.com/shirt.jpg', type: 'shirts' },
            { id: 'extra', image: 'https://cdn.example.com/extra-shoes.jpg', type: 'loafers' },
          ],
        },
        {
          id: 'look-2',
          title: 'Weekend Layers',
          items: [{ id: 'w1', image: 'https://cdn.example.com/knit.jpg', macroCategory: 'outerwear' }],
        },
      ]);

      expect(previews).toEqual([
        {
          id: 'look-1',
          title: 'Editorial Tailoring',
          items: [
            { id: 't1', image: 'https://cdn.example.com/shirt.jpg', slot: 'top' },
            { id: 'o1', image: 'https://cdn.example.com/blazer.jpg', slot: 'outerwear' },
            { id: 'b1', image: 'https://cdn.example.com/pants.jpg', slot: 'bottom' },
            { id: 's1', image: 'https://cdn.example.com/shoes.jpg', slot: 'shoes' },
          ],
        },
        {
          id: 'look-2',
          title: 'Weekend Layers',
          items: [{ id: 'w1', image: 'https://cdn.example.com/knit.jpg', slot: 'outerwear' }],
        },
      ]);

      // Caps at 3 looks
      const fourLooks = Array.from({ length: 4 }, (_, i) => ({
        id: `l-${i}`,
        items: [{ id: `i-${i}`, image: `https://cdn.example.com/${i}.jpg` }],
      }));
      expect(extractResolvedOutfitPreviews(fourLooks)).toHaveLength(3);
    });
  });

  describe('buildContextRibbon & themes', () => {
    it('joins only non-empty real signals with middle dots and rounds weather temperature', () => {
      expect(
        buildContextRibbon({
          styleName: ' Old Money ',
          occasionLabel: 'Dinner',
          weatherTemp: 18.6,
          budgetLabel: 'Under $300',
          sourceLabel: 'From wardrobe',
        }),
      ).toBe('Old Money · Dinner · 19°C · Under $300 · From wardrobe');

      expect(
        buildContextRibbon({
          styleName: '   ',
          occasionLabel: 'Work',
          weatherTemp: Number.NaN,
          budgetLabel: '',
        }),
      ).toBe('Work');

      expect(buildContextRibbon({})).toBe('');
      expect(ATELIER_STAGE_THEMES.map((t) => t.id)).toEqual(['director', 'critic', 'editor']);
    });
  });

  describe('resolveStagePreviewPhotos', () => {
    it('locks pinned anchorItem, matches slot categories, and resolves distinct swap & 3 fan looks', () => {
      const result = resolveStagePreviewPhotos(
        [
          { id: 't1', name: 'White Poplin Shirt', macroCategory: 'top', image: 'https://cdn.example.com/top-1.jpg' },
          { id: 't2', name: 'Navy Knit Polo', macroCategory: 'top', image: 'https://cdn.example.com/top-2.jpg' },
          { id: 'o1', name: 'Camel Trench Coat', macroCategory: 'outerwear', image: 'https://cdn.example.com/outer-1.jpg' },
          { id: 'b1', name: 'Charcoal Trousers', macroCategory: 'bottom', image: 'https://cdn.example.com/bottom-1.jpg' },
          { id: 's1', name: 'Black Chelsea Boots', macroCategory: 'shoes', image: 'https://cdn.example.com/shoes-1.jpg' },
          { id: 's2', name: 'Brown Suede Loafers', macroCategory: 'shoes', image: 'https://cdn.example.com/shoes-2.jpg' },
        ],
        {
          id: 'anchor-1',
          name: 'Navy Overshirt',
          macroCategory: 'outerwear',
          image: 'https://cdn.example.com/anchor-outer.jpg',
        },
      );

      expect(result.slots).toEqual({
        top: 'https://cdn.example.com/top-1.jpg',
        outerwear: 'https://cdn.example.com/anchor-outer.jpg',
        bottom: 'https://cdn.example.com/bottom-1.jpg',
        shoes: 'https://cdn.example.com/shoes-1.jpg',
      });
      expect(result.swapReplacementUri).toBe('https://cdn.example.com/shoes-2.jpg');

      // Anchor remains locked across all 3 fan looks while top/shoes rotate for variety
      expect(result.fanLooks[0].outerwear).toBe('https://cdn.example.com/anchor-outer.jpg');
      expect(result.fanLooks[1].outerwear).toBe('https://cdn.example.com/anchor-outer.jpg');
      expect(result.fanLooks[2].outerwear).toBe('https://cdn.example.com/anchor-outer.jpg');
      expect(result.fanLooks[0].top).toBe('https://cdn.example.com/top-1.jpg');
      expect(result.fanLooks[1].top).toBe('https://cdn.example.com/top-2.jpg');
      expect(result.fanLooks[1].shoes).toBe('https://cdn.example.com/shoes-2.jpg');

      expect(result.prefetchUris).toContain('https://cdn.example.com/anchor-outer.jpg');
      expect(result.prefetchUris).toContain('https://cdn.example.com/shoes-2.jpg');

      // Dynamic slotPools lock pinned anchor to 1 photo while giving non-anchor slots multiple audition candidates
      expect(result.slotPools.outerwear).toEqual(['https://cdn.example.com/anchor-outer.jpg']);
      expect(result.slotPools.top).toEqual([
        'https://cdn.example.com/top-1.jpg',
        'https://cdn.example.com/top-2.jpg',
      ]);
      expect(result.slotPools.shoes).toEqual([
        'https://cdn.example.com/shoes-1.jpg',
        'https://cdn.example.com/shoes-2.jpg',
      ]);
      expect(result.poolUris[0]).toBe('https://cdn.example.com/anchor-outer.jpg');
      expect(result.poolUris.length).toBeGreaterThanOrEqual(6);
    });

    it('drops invalid or duplicate URIs and returns null slots on empty pools', () => {
      const empty = resolveStagePreviewPhotos([], null);
      expect(empty.slots).toEqual({ top: null, outerwear: null, bottom: null, shoes: null });
      expect(empty.swapReplacementUri).toBeNull();
      expect(empty.poolUris).toEqual([]);
      expect(empty.slotPools).toEqual({ top: [], outerwear: [], bottom: [], shoes: [] });
      expect(empty.prefetchUris).toEqual([]);

      const deduped = resolveStagePreviewPhotos([
        { id: 'bad', name: 'Shirt', image: '/relative/path.png' },
        { id: 'ok1', name: 'Tee', macroCategory: 'top', image: 'https://cdn.example.com/dup.jpg' },
        { id: 'dup', name: 'Pants', macroCategory: 'bottom', image: 'https://cdn.example.com/dup.jpg' },
      ]);
      expect(deduped.slots.top).toBe('https://cdn.example.com/dup.jpg');
      expect(deduped.slots.bottom).toBeNull();
      expect(deduped.swapReplacementUri).toBeNull();
      expect(deduped.poolUris).toEqual(['https://cdn.example.com/dup.jpg']);
      expect(deduped.prefetchUris).toEqual(['https://cdn.example.com/dup.jpg']);
    });

    it('caps interleaved poolUris at 24 across multi-category pools', () => {
      const largePool = Array.from({ length: 30 }, (_, idx) => ({
        id: `item-${idx}`,
        name: `Candidate ${idx}`,
        macroCategory: (['top', 'outerwear', 'bottom', 'shoes'] as const)[idx % 4],
        image: `https://cdn.example.com/pool-${idx}.jpg`,
      }));
      const resolved = resolveStagePreviewPhotos(largePool, null);
      expect(resolved.poolUris).toHaveLength(24);
      expect(resolved.prefetchUris).toHaveLength(24);
      expect(new Set(resolved.poolUris).size).toBe(24);
      expect(resolved.slotPools.top.length).toBeGreaterThan(1);
    });
  });

  describe('buildRunwayRows', () => {
    it('always builds two 8-card alternating rows with distinct fallbackVariants on empty pools', () => {
      const rows = buildRunwayRows([], null);
      expect(rows.upperRow).toHaveLength(8);
      expect(rows.lowerRow).toHaveLength(8);

      expect(rows.upperRow.map((c) => c.slot)).toEqual([
        'top', 'outerwear', 'top', 'outerwear', 'top', 'outerwear', 'top', 'outerwear',
      ]);
      expect(rows.lowerRow.map((c) => c.slot)).toEqual([
        'bottom', 'shoes', 'bottom', 'shoes', 'bottom', 'shoes', 'bottom', 'shoes',
      ]);

      expect(rows.upperRow.every((c) => c.uri === null)).toBe(true);
      expect(rows.lowerRow.every((c) => c.uri === null)).toBe(true);
      expect(new Set(rows.upperRow.map((c) => c.fallbackVariant)).size).toBe(8);
      expect(new Set(rows.lowerRow.map((c) => c.fallbackVariant)).size).toBe(8);
      expect(new Set([...rows.upperRow, ...rows.lowerRow].map((c) => c.fallbackVariant)).size).toBe(16);
    });

    it('fills slot-matched items first, deduplicates URIs, fills remaining slots from pool, and pins anchor at index 0', () => {
      const items = [
        { id: 't1', name: 'White Shirt', macroCategory: 'top', image: 'https://cdn.example.com/t1.jpg' },
        { id: 't2', name: 'Blue Shirt', macroCategory: 'top', image: 'https://cdn.example.com/t2.jpg' },
        { id: 'o1', name: 'Wool Blazer', macroCategory: 'outerwear', image: 'https://cdn.example.com/o1.jpg' },
        { id: 'b1', name: 'Chinos', macroCategory: 'bottom', image: 'https://cdn.example.com/b1.jpg' },
        { id: 's1', name: 'Loafers', macroCategory: 'shoes', image: 'https://cdn.example.com/s1.jpg' },
        { id: 'dup', name: 'Duplicate Loafers', macroCategory: 'shoes', image: 'https://cdn.example.com/s1.jpg' },
        { id: 'bad', name: 'Invalid', macroCategory: 'top', image: '/local/bad.png' },
        { id: 'extra1', name: 'Extra Top', macroCategory: 'top', image: 'https://cdn.example.com/t3.jpg' },
      ];
      const anchor = {
        id: 'anchor-bottom',
        name: 'Pleated Trousers',
        macroCategory: 'bottom',
        image: 'https://cdn.example.com/anchor-pants.jpg',
      };

      const rows = buildRunwayRows(items, anchor);
      expect(rows.upperRow).toHaveLength(8);
      expect(rows.lowerRow).toHaveLength(8);

      // Anchor placed at lowerRow[0] since its slot is bottom
      expect(rows.lowerRow[0].uri).toBe('https://cdn.example.com/anchor-pants.jpg');
      expect(rows.lowerRow[0].slot).toBe('bottom');
      // Bottom/shoes stay in lowerRow even though upperRow had empty slots
      const lowerUris = rows.lowerRow.map((c) => c.uri).filter(Boolean);
      expect(lowerUris).toContain('https://cdn.example.com/b1.jpg');
      expect(lowerUris).toContain('https://cdn.example.com/s1.jpg');

      // Upper row prioritizes tops/outerwear
      const upperUris = rows.upperRow.map((c) => c.uri).filter(Boolean);
      expect(upperUris).toEqual([
        'https://cdn.example.com/t1.jpg',
        'https://cdn.example.com/o1.jpg',
        'https://cdn.example.com/t2.jpg',
        'https://cdn.example.com/t3.jpg',
      ]);

      // All non-null URIs across both rows are deduplicated (no duplicates back-to-back or anywhere)
      const allNonNull = [...upperUris, ...lowerUris];
      expect(new Set(allNonNull).size).toBe(allNonNull.length);
    });

    it('places outerwear anchor at upperRow[0] and keeps alternating slots', () => {
      const rows = buildRunwayRows(
        [{ id: 't1', macroCategory: 'top', image: 'https://cdn.example.com/t1.jpg' }],
        { id: 'anc-o', macroCategory: 'outerwear', image: 'https://cdn.example.com/anchor-coat.jpg' },
      );
      expect(rows.upperRow[0].uri).toBe('https://cdn.example.com/anchor-coat.jpg');
      expect(rows.upperRow[0].slot).toBe('outerwear');
      expect(rows.upperRow[1].slot).toBe('top');
      expect(rows.upperRow[1].uri).toBe('https://cdn.example.com/t1.jpg');
    });
  });

  describe('formatPoolLabel', () => {
    it('formats exact pool counts, plus-suffix when poolHasMore, fallback counts, and null when empty', () => {
      expect(formatPoolLabel(140, true, 12)).toBe('140+');
      expect(formatPoolLabel(38, false, 12)).toBe('38');
      expect(formatPoolLabel(undefined, false, 24)).toBe('24');
      expect(formatPoolLabel(0, true, 0)).toBeNull();
      expect(formatPoolLabel(Number.NaN, false, undefined)).toBeNull();
    });
  });

  describe('resolveMakerScreenPhase', () => {
    it('returns thinking whenever loading or revealing outfits, results once settled, and setup when empty', () => {
      expect(
        resolveMakerScreenPhase({ loading: true, outfitsCount: 0, isRevealingOutfits: false }),
      ).toBe('thinking');
      expect(
        resolveMakerScreenPhase({ loading: true, outfitsCount: 3, isRevealingOutfits: true }),
      ).toBe('thinking');
      expect(
        resolveMakerScreenPhase({ loading: true, outfitsCount: 3, isRevealingOutfits: false }),
      ).toBe('thinking');
      expect(
        resolveMakerScreenPhase({ loading: false, outfitsCount: 3, isRevealingOutfits: true }),
      ).toBe('thinking');
      expect(
        resolveMakerScreenPhase({ loading: false, outfitsCount: 3, isRevealingOutfits: false }),
      ).toBe('results');
      expect(
        resolveMakerScreenPhase({ loading: false, outfitsCount: 0, isRevealingOutfits: false }),
      ).toBe('setup');
    });
  });

  describe('buildStage2Lookboards', () => {
    it('always returns 5 lookboards with null slots on empty pools and swap strictly on Look 2', () => {
      const lookboards = buildStage2Lookboards([], null);
      expect(lookboards).toHaveLength(5);
      expect(lookboards.map((l) => l.id)).toEqual([
        'stage2-look-1',
        'stage2-look-2',
        'stage2-look-3',
        'stage2-look-4',
        'stage2-look-5',
      ]);
      expect(lookboards.map((l) => l.lookNumber)).toEqual([1, 2, 3, 4, 5]);
      expect(lookboards.map((l) => l.isSwapLook)).toEqual([false, true, false, false, false]);
      for (const lb of lookboards) {
        expect(lb.items).toEqual({ top: null, outerwear: null, bottom: null, shoes: null });
        expect(lb.swapSlot).toBe('shoes');
        expect(lb.swapReplacementUri).toBeNull();
      }
    });

    it('locks pinned anchor across all 5 lookboards, varies non-anchor slots, and computes distinct swapReplacementUri on Look 2', () => {
      const items = [
        { id: 't1', macroCategory: 'top', image: 'https://cdn.example.com/t1.jpg' },
        { id: 't2', macroCategory: 'top', image: 'https://cdn.example.com/t2.jpg' },
        { id: 'o1', macroCategory: 'outerwear', image: 'https://cdn.example.com/o1.jpg' },
        { id: 'o2', macroCategory: 'outerwear', image: 'https://cdn.example.com/o2.jpg' },
        { id: 'b1', macroCategory: 'bottom', image: 'https://cdn.example.com/b1.jpg' },
        { id: 'b2', macroCategory: 'bottom', image: 'https://cdn.example.com/b2.jpg' },
        { id: 's1', macroCategory: 'shoes', image: 'https://cdn.example.com/s1.jpg' },
        { id: 's2', macroCategory: 'shoes', image: 'https://cdn.example.com/s2.jpg' },
        { id: 's3', macroCategory: 'shoes', image: 'https://cdn.example.com/s3.jpg' },
      ];
      const anchor = {
        id: 'anchor-shoes',
        macroCategory: 'shoes',
        image: 'https://cdn.example.com/anchor-loafers.jpg',
      };

      const lookboards = buildStage2Lookboards(items, anchor);
      expect(lookboards).toHaveLength(5);

      for (const lb of lookboards) {
        expect(lb.items.shoes).toBe('https://cdn.example.com/anchor-loafers.jpg');
        expect(lb.swapSlot).toBe('outerwear');
      }

      // Non-anchor slots cycle for genuine variety across lookboards
      expect(lookboards[0].items.top).toBe('https://cdn.example.com/t1.jpg');
      expect(lookboards[1].items.top).toBe('https://cdn.example.com/t2.jpg');
      expect(lookboards[0].items.outerwear).toBe('https://cdn.example.com/o1.jpg');
      expect(lookboards[1].items.outerwear).toBe('https://cdn.example.com/o2.jpg');

      // Strictly Look 2 has isSwapLook and distinct swapReplacementUri !== items[swapSlot]
      expect(lookboards[1].isSwapLook).toBe(true);
      expect(lookboards[1].swapReplacementUri).toBeTruthy();
      expect(lookboards[1].swapReplacementUri).not.toBe(lookboards[1].items.outerwear);
      expect(lookboards[0].swapReplacementUri).toBeNull();
      expect(lookboards[2].swapReplacementUri).toBeNull();
    });

    it('includes stage2 lookboard URIs in resolveStagePreviewPhotos prefetchUris (cap 24)', () => {
      const items = Array.from({ length: 12 }, (_, idx) => ({
        id: `item-${idx}`,
        macroCategory: (['top', 'outerwear', 'bottom', 'shoes'] as const)[idx % 4],
        image: `https://cdn.example.com/s2-${idx}.jpg`,
      }));
      const preview = resolveStagePreviewPhotos(items, null);
      const lookboards = buildStage2Lookboards(items, null);
      expect(preview.prefetchUris.length).toBeLessThanOrEqual(24);
      expect(preview.prefetchUris).toContain(lookboards[1].swapReplacementUri);
      expect(preview.prefetchUris).toContain(lookboards[4].items.top);
    });
  });
});
