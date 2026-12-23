import { aiProvider } from '../../src/services/aiProviderService';
const mockInvoke = jest.fn();
jest.mock('../../lib/supabase', () => ({
  supabase: { functions: { invoke: (...args: unknown[]) => mockInvoke(...args) } },
}));
const pieces = ['White cotton shirt', 'Fine cardigan', 'Chino trousers', 'Leather loafers'].map(
  (name, i) => ({
    id: `piece-${i}`,
    name,
    macroCategory: ['top', 'outerwear', 'bottom', 'shoes'][i],
  })
);
beforeEach(() => mockInvoke.mockReset());
it.each([pieces.slice(1), [pieces[0], pieces[0], ...pieces.slice(2)]])(
  'invalid provider output never becomes a random subset fallback',
  async (items) => {
    mockInvoke.mockResolvedValue({ data: { outfits: [{ items }] }, error: null });
    const result = await aiProvider.generateOutfit(
      pieces.map((p) => p.id),
      'Weekend'
    );
    expect(result).toMatchObject({ success: false, error: 'insufficient_candidates', items: [] });
    expect(mockInvoke).toHaveBeenCalledTimes(1);
  }
);
it('offline or quota failure does not trigger a second provider call', async () => {
  mockInvoke.mockResolvedValue({ data: null, error: { status: 429 } });
  expect(
    await aiProvider.generateOutfit(
      pieces.map((p) => p.id),
      'Weekend'
    )
  ).toMatchObject({ success: false, items: [] });
  expect(mockInvoke).toHaveBeenCalledTimes(1);
});
it('retains the IDs of a valid canonical quartet', async () => {
  mockInvoke.mockResolvedValue({
    data: { outfits: [{ items: pieces, style: 'casual' }] },
    error: null,
  });
  expect(
    await aiProvider.generateOutfit(
      pieces.map((p) => p.id),
      'Weekend'
    )
  ).toMatchObject({ success: true, items: pieces.map((p) => p.id) });
});

it('sends valid Stylist 6 admission fields without pinning the full wardrobe as requiredIds and accepts 3-piece/dress best-match responses', async () => {
  mockInvoke.mockResolvedValue({
    data: {
      success: true,
      status: 'partial',
      generationVersion: 'stylist-6-cloud-staging-1',
      diagnostics: { bestMatchFallback: true },
      visualReceipt: { displayedJudged: 0, displayedLooks: 1, visualApproval: 'best_match_fallback' },
      outfits: [{
        id: 'outfit_1',
        style: 'casual',
        occasion: 'Weekend',
        confidence: 0.78,
        description: 'Best available dress pairing.',
        items: [
          { id: 'dress-1', name: 'Silk slip dress', macroCategory: 'dress', isShopItem: false },
          { id: 'shoe-1', name: 'Leather flats', macroCategory: 'shoes', isShopItem: false },
        ],
      }],
    },
    error: null,
  });
  const result = await aiProvider.generateOutfit(
    ['top-1', 'top-2', 'bottom-1', 'shoe-1', 'dress-1'],
    'Weekend',
    { temp: 22, condition: 'clear' },
  );
  expect(mockInvoke).toHaveBeenCalledWith('aiw-stylist6-node-staging', {
    body: expect.objectContaining({
      stylePreferences: 'Casual',
      occasion: 'Weekend',
      weather: { temp: 22, condition: 'clear' },
      wardrobeOnly: true,
      limit: 1,
    }),
  });
  expect(mockInvoke.mock.calls[0][1].body.selectedItemIds).toBeUndefined();
  expect(result).toMatchObject({ success: true, items: ['dress-1', 'shoe-1'] });
});

it('rejects unverified partial Stylist 6 responses in aiProviderService', async () => {
  mockInvoke.mockResolvedValue({
    data: {
      success: true,
      status: 'partial',
      generationVersion: 'stylist-6-cloud-staging-1',
      outfits: [{ items: pieces, style: 'casual' }],
    },
    error: null,
  });
  const result = await aiProvider.generateOutfit(
    pieces.map((p) => p.id),
    'Weekend',
  );
  expect(result).toMatchObject({ success: false, error: 'insufficient_candidates', items: [] });
});
