import { prewarmTabs, prewarmTab, __resetTabPrewarmForTests } from '../../src/services/tabPrewarmService';
import { authEvents } from '../../store/authEvents';
import useAuthStore from '../../store/auth';
import useWardrobeStore from '../../store/wardrobeStore';

const mockPrefetch = jest.fn().mockResolvedValue(true);
const mockPrefetchShopCatalog = jest.fn().mockResolvedValue(undefined);
const mockGetCachedShopCatalog = jest.fn().mockReturnValue([]);
const mockPrefetchFeaturedCapsules = jest.fn().mockResolvedValue(undefined);
const mockGetCachedFeaturedCapsules = jest.fn().mockReturnValue([]);
const mockPrefetchGuideLooks = jest.fn().mockResolvedValue([]);
const mockGetCachedGuideLooks = jest.fn().mockReturnValue([]);
const mockLoadGuideContent = jest.fn().mockResolvedValue(null);
const mockGetCachedGuideContent = jest.fn().mockReturnValue(null);
const mockLoadStylistCatalogInventory = jest.fn().mockResolvedValue([]);
const mockPrefetchMannequinViews = jest.fn().mockResolvedValue(undefined);

jest.mock('../../src/components/MediaImage', () => ({
    ExpoImage: {
        prefetch: (...args: unknown[]) => mockPrefetch(...args),
    },
}));

jest.mock('../../hooks/useShopCatalog', () => ({
    prefetchShopCatalog: (...args: unknown[]) => mockPrefetchShopCatalog(...args),
    getCachedShopCatalog: (...args: unknown[]) => mockGetCachedShopCatalog(...args),
}));

jest.mock('../../hooks/useFeaturedCapsules', () => ({
    prefetchFeaturedCapsules: (...args: unknown[]) => mockPrefetchFeaturedCapsules(...args),
    getCachedFeaturedCapsules: (...args: unknown[]) => mockGetCachedFeaturedCapsules(...args),
}));

jest.mock('../../hooks/useGuideLooks', () => ({
    prefetchGuideLooks: (...args: unknown[]) => mockPrefetchGuideLooks(...args),
    getCachedGuideLooks: (...args: unknown[]) => mockGetCachedGuideLooks(...args),
}));

jest.mock('../../src/services/mannequinService', () => ({
    prefetchMannequinViews: (...args: unknown[]) => mockPrefetchMannequinViews(...args),
}));

jest.mock('../../src/services/guideContent', () => ({
    loadGuideContent: (...args: unknown[]) => mockLoadGuideContent(...args),
    getCachedGuideContent: (...args: unknown[]) => mockGetCachedGuideContent(...args),
}));

jest.mock('../../src/services/stylistCatalogInventory', () => ({
    loadStylistCatalogInventory: (...args: unknown[]) => mockLoadStylistCatalogInventory(...args),
}));

jest.mock('../../src/utils/imageUrl', () => ({
    getThumbnailUrl: (url: string) => (url ? `${url}?thumb=1` : ''),
    getLookbookCardImageUrl: (url: string) => (url ? `${url}?lookbook=1` : ''),
}));

jest.mock('../../store/auth', () => ({
    __esModule: true,
    default: jest.requireActual('zustand').create(() => ({
        isAuthenticated: false,
        session: null,
    })),
}));

jest.mock('../../store/wardrobeStore', () => ({
    __esModule: true,
    default: jest.requireActual('zustand').create(() => ({
        items: [],
    })),
}));

const OWNER = '11111111-1111-4111-8111-111111111111';
const OTHER = '22222222-2222-4222-8222-222222222222';
const PRIVATE_OWNER_THUMB = `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER}/item-1/thumbnail.jpg`;
const PRIVATE_OWNER_ORIG = `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER}/item-1/original.jpg`;
const PRIVATE_OTHER_THUMB = `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OTHER}/item-2/thumbnail.jpg`;

beforeEach(() => {
    jest.useFakeTimers();
    jest.clearAllMocks();
    __resetTabPrewarmForTests();
    authEvents.emitLogout();
    useAuthStore.setState({ isAuthenticated: false, session: null } as never);
    useWardrobeStore.setState({ items: [] } as never);
    mockGetCachedShopCatalog.mockReturnValue([]);
    mockGetCachedFeaturedCapsules.mockReturnValue([]);
    mockGetCachedGuideLooks.mockReturnValue([]);
    mockGetCachedGuideContent.mockReturnValue(null);
});

afterEach(() => {
    jest.useRealTimers();
});

test('reads warm discovery catalog and prefetches thumbnails in bounded batches of 6', async () => {
    const discoveryItems = Array.from({ length: 8 }, (_, i) => ({
        id: `disc-${i}`,
        imageUrl: `https://cdn.example.com/item-${i}.jpg`,
    }));
    const capsuleItems = Array.from({ length: 4 }, (_, i) => ({
        id: `cap-${i}`,
        imageUrl: `https://cdn.example.com/cap-${i}.jpg`,
    }));

    mockGetCachedShopCatalog.mockImplementation(({ category, discovery }: { category?: string; discovery?: boolean }) => {
        if (category === 'all' && discovery === true) return discoveryItems;
        return [];
    });
    mockGetCachedFeaturedCapsules.mockReturnValue(capsuleItems);

    const run = prewarmTabs();
    await jest.advanceTimersByTimeAsync(350);
    await run;

    expect(mockPrefetchShopCatalog).toHaveBeenCalledWith({ category: 'all', source: 'all', discovery: true });
    expect(mockGetCachedShopCatalog).toHaveBeenCalledWith({ category: 'all', source: 'all', discovery: true });

    // 8 discovery + 4 capsules = 12 URLs -> 2 batches of 6
    expect(mockPrefetch).toHaveBeenCalledTimes(2);
    expect(mockPrefetch.mock.calls[0][0]).toHaveLength(6);
    expect(mockPrefetch.mock.calls[1][0]).toHaveLength(6);
    expect(mockPrefetch.mock.calls[0][0][0]).toBe('https://cdn.example.com/item-0.jpg?thumb=1');
    expect(mockPrefetch.mock.calls[0][1]).toBe('memory-disk');
});

test('never prefetches private wardrobe-images when logged out', async () => {
    useWardrobeStore.setState({
        items: [
            { id: 'w1', userId: OWNER, imageUrl: PRIVATE_OWNER_ORIG, thumbnailUrl: PRIVATE_OWNER_THUMB },
        ],
    } as never);
    mockGetCachedShopCatalog.mockImplementation(({ category, discovery }: { category?: string; discovery?: boolean }) =>
        category === 'all' && discovery === true
            ? [{ id: 'p1', imageUrl: 'https://cdn.example.com/public.jpg' }]
            : [],
    );

    const run = prewarmTabs();
    await jest.advanceTimersByTimeAsync(350);
    await run;

    expect(mockPrefetch).toHaveBeenCalledTimes(1);
    expect(mockPrefetch.mock.calls[0][0]).toEqual(['https://cdn.example.com/public.jpg?thumb=1']);
});

test('prefetches owner thumbnailUrl (not original or foreign owner) when authenticated', async () => {
    authEvents.emitLogin(OWNER);
    useAuthStore.setState({
        isAuthenticated: true,
        session: { user: { id: OWNER }, access_token: 'tok-123' },
    } as never);
    useWardrobeStore.setState({
        items: [
            { id: 'w1', userId: OWNER, imageUrl: PRIVATE_OWNER_ORIG, thumbnailUrl: PRIVATE_OWNER_THUMB },
            { id: 'w2', userId: OTHER, imageUrl: PRIVATE_OTHER_THUMB, thumbnailUrl: PRIVATE_OTHER_THUMB },
        ],
    } as never);

    const run = prewarmTabs();
    await jest.advanceTimersByTimeAsync(350);
    await run;

    expect(mockPrefetch).toHaveBeenCalledTimes(1);
    expect(mockPrefetch.mock.calls[0][0]).toEqual([PRIVATE_OWNER_THUMB]);
});

test('prewarms guide looks covers first with getLookbookCardImageUrl and prewarmTab fires guide looks on Inspo', async () => {
    mockGetCachedGuideLooks.mockReturnValue([
        { id: 'l1', image_url: 'https://cdn.example.com/look-1.jpg' },
        { id: 'l2', image_url: 'https://cdn.example.com/look-2.jpg' },
    ]);

    const run = prewarmTabs();
    await jest.advanceTimersByTimeAsync(350);
    await run;

    expect(mockPrefetchGuideLooks).toHaveBeenCalledTimes(1);
    expect(mockPrefetch.mock.calls[0][0]).toEqual([
        'https://cdn.example.com/look-1.jpg?lookbook=1',
        'https://cdn.example.com/look-2.jpg?lookbook=1',
    ]);

    prewarmTab('Inspo');
    expect(mockPrefetchGuideLooks).toHaveBeenCalledTimes(2);
});
