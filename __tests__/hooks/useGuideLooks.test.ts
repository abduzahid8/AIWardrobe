import AsyncStorage from '@react-native-async-storage/async-storage';
import { act, renderHook, waitFor } from '@testing-library/react-native';
import { supabase } from '../../lib/supabase';
import {
    useGuideLooks,
    prefetchGuideLooks,
    getCachedGuideLooks,
    hydrateGuideLooksFromDisk,
    __resetGuideLooksCacheForTests,
    GUIDE_LOOKS_DISK_CACHE_KEY,
    GUIDE_LOOKS_PAGE_SIZE,
    type GuideLook,
} from '../../hooks/useGuideLooks';

const mockPrefetch = jest.fn().mockResolvedValue(true);

jest.mock('../../src/components/MediaImage', () => ({
    ExpoImage: {
        prefetch: (...args: unknown[]) => mockPrefetch(...args),
    },
}));

function makeLook(index: number, products: any[] = []): any {
    return {
        id: `look-${index}`,
        brand: 'Canali',
        collection_name: 'SS27',
        title: `Look ${index}`,
        image_url: `https://canali.vtexassets.com/assets/vtex.file-manager-graphql/images/look-${index}.jpg`,
        source_url: 'https://intl.canali.com',
        sort_order: index * 10,
        products,
    };
}

function mockSupabaseSingleQuery(pages: Record<number, any[]>, error?: { code?: string; message: string }) {
    const fromMock = supabase.from as jest.Mock;
    fromMock.mockImplementation((table: string) => {
        if (table !== 'inspo_looks') {
            throw new Error(`Unexpected table ${table}`);
        }
        return {
            select: () => ({
                eq: () => ({
                    order: () => ({
                        range: (from: number) => {
                            if (error) {
                                return Promise.resolve({ data: null, error });
                            }
                            const page = Math.floor(from / GUIDE_LOOKS_PAGE_SIZE);
                            return Promise.resolve({ data: pages[page] ?? [], error: null });
                        },
                    }),
                }),
            }),
        };
    });
}

beforeEach(async () => {
    jest.clearAllMocks();
    __resetGuideLooksCacheForTests();
    await AsyncStorage.clear();
});

describe('useGuideLooks', () => {
    it('fetches looks + active products in a single embedded query, sorts products, and prefetches first 6 covers', async () => {
        const page0 = Array.from({ length: 8 }, (_, i) =>
            makeLook(
                i + 1,
                i === 0
                    ? [
                          {
                              id: 'p-2',
                              look_id: 'look-1',
                              name: 'Trousers',
                              category: 'BOTTOM',
                              image_url: 'https://cdn.example.com/p2.jpg',
                              price: 500,
                              currency: 'USD',
                              product_url: 'https://example.com/p2',
                              sort_order: 20,
                              is_active: true,
                          },
                          {
                              id: 'p-inactive',
                              look_id: 'look-1',
                              name: 'Hidden',
                              category: 'TOP',
                              image_url: 'https://cdn.example.com/p0.jpg',
                              price: 100,
                              currency: 'USD',
                              product_url: 'https://example.com/p0',
                              sort_order: 5,
                              is_active: false,
                          },
                          {
                              id: 'p-1',
                              look_id: 'look-1',
                              name: 'Jacket',
                              category: 'LAYER',
                              image_url: 'https://cdn.example.com/p1.jpg',
                              price: 1200,
                              currency: 'USD',
                              product_url: 'https://example.com/p1',
                              sort_order: 10,
                              is_active: true,
                          },
                      ]
                    : []
            )
        );
        mockSupabaseSingleQuery({ 0: page0 });

        const { result } = renderHook(() => useGuideLooks());

        await waitFor(() => expect(result.current.loading).toBe(false));
        expect(result.current.items).toHaveLength(8);
        expect(result.current.hasMore).toBe(false);
        expect(result.current.items[0].products.map((p) => p.id)).toEqual(['p-1', 'p-2']);

        // First 6 covers prefetched with concurrency 4 (batches of 4 and 2)
        await waitFor(() => expect(mockPrefetch).toHaveBeenCalledTimes(2));
        expect(mockPrefetch.mock.calls[0][0]).toHaveLength(4);
        expect(mockPrefetch.mock.calls[1][0]).toHaveLength(2);
        expect(mockPrefetch.mock.calls[0][0][0]).toContain('width=540&aspect=true');
        expect(mockPrefetch.mock.calls[0][1]).toBe('memory-disk');
    });

    it('falls back to 2-query path only on PostgREST relationship/schema error', async () => {
        const fromMock = supabase.from as jest.Mock;
        fromMock.mockImplementation((table: string) => {
            if (table === 'inspo_looks') {
                return {
                    select: (cols: string) => ({
                        eq: () => ({
                            order: () => ({
                                range: () => {
                                    if (cols.includes('products:inspo_look_products')) {
                                        return Promise.resolve({
                                            data: null,
                                            error: { code: 'PGRST200', message: 'Could not find a relationship' },
                                        });
                                    }
                                    return Promise.resolve({ data: [makeLook(1)], error: null });
                                },
                            }),
                        }),
                    }),
                };
            }
            if (table === 'inspo_look_products') {
                return {
                    select: () => ({
                        in: () => ({
                            eq: () => ({
                                order: () =>
                                    Promise.resolve({
                                        data: [
                                            {
                                                id: 'prod-1',
                                                look_id: 'look-1',
                                                name: 'Shirt',
                                                category: 'TOP',
                                                image_url: 'https://cdn.example.com/shirt.jpg',
                                                price: 200,
                                                currency: 'USD',
                                                product_url: 'https://example.com/shirt',
                                                sort_order: 10,
                                            },
                                        ],
                                        error: null,
                                    }),
                            }),
                        }),
                    }),
                };
            }
            throw new Error(`Unexpected table ${table}`);
        });

        const items = await prefetchGuideLooks();
        expect(items).toHaveLength(1);
        expect(items[0].products).toHaveLength(1);
        expect(items[0].products[0].id).toBe('prod-1');
    });

    it('skips network on refresh(false) when fresh and refetches on refresh(true)', async () => {
        const page0 = [makeLook(1)];
        mockSupabaseSingleQuery({ 0: page0 });

        const { result } = renderHook(() => useGuideLooks());
        await waitFor(() => expect(result.current.loading).toBe(false));
        const initialCalls = (supabase.from as jest.Mock).mock.calls.length;

        await act(async () => {
            await result.current.refresh(false);
        });
        expect((supabase.from as jest.Mock).mock.calls.length).toBe(initialCalls);

        await act(async () => {
            await result.current.refresh(true);
        });
        expect((supabase.from as jest.Mock).mock.calls.length).toBeGreaterThan(initialCalls);
    });

    it('supports pagination via loadMore when page 0 has PAGE_SIZE items', async () => {
        const page0 = Array.from({ length: GUIDE_LOOKS_PAGE_SIZE }, (_, i) => makeLook(i + 1));
        const page1 = [makeLook(13), makeLook(14)];
        mockSupabaseSingleQuery({ 0: page0, 1: page1 });

        const { result } = renderHook(() => useGuideLooks());
        await waitFor(() => expect(result.current.loading).toBe(false));
        expect(result.current.hasMore).toBe(true);
        expect(result.current.items).toHaveLength(GUIDE_LOOKS_PAGE_SIZE);

        await act(async () => {
            await result.current.loadMore();
        });
        expect(result.current.items).toHaveLength(14);
        expect(result.current.hasMore).toBe(false);
    });

    it('hydrates valid L2 disk snapshot immediately on cold start and ignores invalid entries', async () => {
        const validLook: GuideLook = makeLook(1);
        await AsyncStorage.setItem(
            GUIDE_LOOKS_DISK_CACHE_KEY,
            JSON.stringify([validLook, { bad: 'shape' }])
        );

        const hydrated = await hydrateGuideLooksFromDisk();
        expect(hydrated).toHaveLength(1);
        expect(hydrated[0].id).toBe('look-1');
        expect(getCachedGuideLooks()).toHaveLength(1);
    });
});
