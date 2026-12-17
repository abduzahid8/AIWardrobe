import {
  THINKING_ACT_PALETTES,
  computeChoreographyLayout,
  isVisualCritiqueEnabled,
  resolveThinkingTimings,
  selectChoreographyGarments,
  type CardTargetPose,
  type ChoreographyClothingItem,
} from '../../src/utils/thinkingChoreography';

function assertPosesWithinStage(
  poses: readonly CardTargetPose[],
  width: number,
  height: number,
  cardW: number,
  cardH: number,
) {
  expect(poses).toHaveLength(6);
  for (const pose of poses) {
    const halfW = (cardW * pose.scale) / 2;
    const halfH = (cardH * pose.scale) / 2;
    expect(pose.x - halfW).toBeGreaterThanOrEqual(0);
    expect(pose.x + halfW).toBeLessThanOrEqual(width);
    expect(pose.y - halfH).toBeGreaterThanOrEqual(0);
    expect(pose.y + halfH).toBeLessThanOrEqual(height);
  }
}

describe('thinkingChoreography', () => {
  describe('computeChoreographyLayout geometry bounds', () => {
    it.each([
      { label: 'iPhone SE', width: 375, height: 420 },
      { label: 'iPhone 15', width: 393, height: 560 },
      { label: 'iPhone 16 Pro Max', width: 430, height: 620 },
      { label: 'Compact', width: 320, height: 260 },
    ])('keeps all 6 cards inside [0, width] x [0, height] across all acts on $label ($widthx$height)', ({ width, height }) => {
      const layout = computeChoreographyLayout(width, height);

      expect(layout.width).toBe(width);
      expect(layout.height).toBe(height);
      expect(layout.orbitBaseAnglesDeg).toHaveLength(6);

      // Act 1 Orbit bounds across full 360-degree revolution
      for (const baseAngle of layout.orbitBaseAnglesDeg) {
        for (let delta = 0; delta < 360; delta += 15) {
          const rad = ((baseAngle + delta) * Math.PI) / 180;
          const x = layout.cx + Math.cos(rad) * layout.orbitRadius;
          const y = layout.cy + Math.sin(rad) * layout.orbitRadius;
          expect(x - layout.cardW / 2).toBeGreaterThanOrEqual(0);
          expect(x + layout.cardW / 2).toBeLessThanOrEqual(width);
          expect(y - layout.cardH / 2).toBeGreaterThanOrEqual(0);
          expect(y + layout.cardH / 2).toBeLessThanOrEqual(height);
        }
      }

      // Act 2 Look Board + Swapped Look Board
      assertPosesWithinStage(layout.critiquePoses, width, height, layout.cardW, layout.cardH);
      assertPosesWithinStage(layout.critiqueSwappedPoses, width, height, layout.cardW, layout.cardH);

      // Verify surgical swap replaces slot 1 with slot 4 on the board
      expect(layout.critiqueSwappedPoses[4].x).toBeCloseTo(layout.critiquePoses[1].x, 5);
      expect(layout.critiqueSwappedPoses[4].y).toBeCloseTo(layout.critiquePoses[1].y, 5);
      expect(layout.critiqueSwappedPoses[4].highlight).toBe(true);
      expect(layout.critiqueSwappedPoses[1].highlight).toBe(false);

      // Act 3 Fan focus states (0, 1, 2)
      for (const focusPoses of layout.fanPosesByFocus) {
        assertPosesWithinStage(focusPoses, width, height, layout.cardW, layout.cardH);
      }
    });
  });

  describe('selectChoreographyGarments', () => {
    it('prioritizes anchor into slot 0, interleaves categories, deduplicates URIs, and filters invalid URIs', () => {
      const items: ChoreographyClothingItem[] = [
        { id: 'invalid-empty', image: '   ', category: 'top' },
        { id: 'invalid-rel', image: '/local/shirt.png', category: 'top' },
        { id: 'top-1', image: 'https://cdn.example.com/top-1.jpg', macroCategory: 'top' },
        { id: 'top-1-dup', image: 'https://cdn.example.com/top-1.jpg', macroCategory: 'top' },
        { id: 'top-2', image: 'https://cdn.example.com/top-2.jpg', category: 'shirt' },
        { id: 'outer-1', image: 'https://cdn.example.com/outer-1.jpg', category: 'blazer' },
        { id: 'bottom-1', image: 'https://cdn.example.com/bottom-1.jpg', macroCategory: 'bottom', type: 'trousers' },
        { id: 'shoes-1', image: 'https://cdn.example.com/shoes-1.jpg', name: 'Leather Loafer' },
        { id: 'anchor-shoe', image: 'https://cdn.example.com/anchor.jpg', macroCategory: 'shoes', isAnchor: true },
        { id: 'other-1', image: 'https://cdn.example.com/bag.jpg', category: 'accessory' },
      ];

      const slots = selectChoreographyGarments(items);

      expect(slots).toHaveLength(6);
      expect(slots.map((s) => s.key)).toEqual([
        'slot-0',
        'slot-1',
        'slot-2',
        'slot-3',
        'slot-4',
        'slot-5',
      ]);
      expect(slots.map((s) => s.fallbackIndex)).toEqual([0, 1, 2, 3, 4, 5]);

      // Slot 0 is the anchor
      expect(slots[0]).toMatchObject({
        uri: 'https://cdn.example.com/anchor.jpg',
        isAnchor: true,
        bucket: 'shoes',
      });

      // Remaining slots interleave top -> outerwear -> bottom -> shoes -> other
      expect(slots.slice(1).map((s) => s.uri)).toEqual([
        'https://cdn.example.com/top-1.jpg',
        'https://cdn.example.com/outer-1.jpg',
        'https://cdn.example.com/bottom-1.jpg',
        'https://cdn.example.com/shoes-1.jpg',
        'https://cdn.example.com/bag.jpg',
      ]);
      expect(slots.slice(1).every((s) => !s.isAnchor)).toBe(true);
    });

    it('fills remaining or empty slots cleanly with empty URI fallbacks', () => {
      const emptySlots = selectChoreographyGarments([]);
      expect(emptySlots).toHaveLength(6);
      expect(emptySlots.map((s) => s.uri)).toEqual(['', '', '', '', '', '']);
      expect(emptySlots.map((s) => s.bucket)).toEqual([
        'top',
        'outerwear',
        'bottom',
        'shoes',
        'top',
        'outerwear',
      ]);
      expect(emptySlots.every((s) => !s.isAnchor)).toBe(true);

      const partialSlots = selectChoreographyGarments([
        { id: '1', image: 'https://cdn.example.com/only-one.jpg', category: 'top' },
      ]);
      expect(partialSlots[0].uri).toBe('https://cdn.example.com/only-one.jpg');
      expect(partialSlots.slice(1).every((s) => s.uri === '')).toBe(true);
    });

    it('classifies plural garment nouns (shoes, sneakers, trousers, pants, shirts, jackets, trenches) without macroCategory', () => {
      const pluralItems: ChoreographyClothingItem[] = [
        { id: 'p-top', image: 'https://cdn.example.com/shirts.jpg', category: 'shirts' },
        { id: 'p-outer-1', image: 'https://cdn.example.com/jackets.jpg', type: 'jackets' },
        { id: 'p-outer-2', image: 'https://cdn.example.com/trenches.jpg', name: 'Belted trenches' },
        { id: 'p-bottom-1', image: 'https://cdn.example.com/trousers.jpg', type: 'trousers' },
        { id: 'p-bottom-2', image: 'https://cdn.example.com/pants.jpg', category: 'pants' },
        { id: 'p-shoes-1', image: 'https://cdn.example.com/shoes.jpg', category: 'shoes' },
        { id: 'p-shoes-2', image: 'https://cdn.example.com/sneakers.jpg', type: 'sneakers' },
      ];

      const slots = selectChoreographyGarments(pluralItems);
      expect(slots.slice(0, 4).map((s) => ({ uri: s.uri, bucket: s.bucket }))).toEqual([
        { uri: 'https://cdn.example.com/shirts.jpg', bucket: 'top' },
        { uri: 'https://cdn.example.com/jackets.jpg', bucket: 'outerwear' },
        { uri: 'https://cdn.example.com/trousers.jpg', bucket: 'bottom' },
        { uri: 'https://cdn.example.com/shoes.jpg', bucket: 'shoes' },
      ]);
      expect(slots.slice(4).map((s) => ({ uri: s.uri, bucket: s.bucket }))).toEqual([
        { uri: 'https://cdn.example.com/trenches.jpg', bucket: 'outerwear' },
        { uri: 'https://cdn.example.com/pants.jpg', bucket: 'bottom' },
      ]);
    });
  });

  describe('resolveThinkingTimings, isVisualCritiqueEnabled, and palettes', () => {
    it('returns faster cadence without swap for stylist5 and full 3-act cadence for Stylist 6', () => {
      expect(resolveThinkingTimings('stylist5')).toEqual({
        toAct2Ms: 2800,
        toSwapOffsetMs: null,
        toAct3Ms: 6200,
        subtitleFlipMs: 2400,
        fanFocusCycleMs: 3200,
      });

      expect(resolveThinkingTimings('stylist6cloud')).toEqual({
        toAct2Ms: 7500,
        toSwapOffsetMs: 5000,
        toAct3Ms: 17500,
        subtitleFlipMs: 4200,
        fanFocusCycleMs: 3800,
      });
      expect(resolveThinkingTimings(undefined)).toEqual(resolveThinkingTimings('stylist6cloud'));
    });

    it('enables visual critique only when engine !== stylist5 and nvidiaVisual === true', () => {
      expect(isVisualCritiqueEnabled('stylist6cloud', true)).toBe(true);
      expect(isVisualCritiqueEnabled(undefined, true)).toBe(true);
      expect(isVisualCritiqueEnabled('stylist6cloud', false)).toBe(false);
      expect(isVisualCritiqueEnabled('stylist6cloud', undefined)).toBe(false);
      expect(isVisualCritiqueEnabled('stylist5', true)).toBe(false);
      expect(isVisualCritiqueEnabled('stylist5', false)).toBe(false);
    });

    it('defines 3 act palettes (compose -> critique -> curate)', () => {
      expect(THINKING_ACT_PALETTES.map((p) => p.id)).toEqual(['compose', 'critique', 'curate']);
    });
  });
});
