import { useCallback, useEffect, useRef, useState } from 'react';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../lib/supabase';
import { ExpoImage } from '../src/components/MediaImage';
import { getLookbookCardImageUrl } from '../src/utils/imageUrl';

export interface GuideLookProduct {
    id: string;
    look_id: string;
    name: string;
    category: string;
    image_url: string;
    price: number | null;
    currency: string | null;
    product_url: string;
    sort_order: number;
}

export interface GuideLook {
    id: string;
    brand: string;
    collection_name: string;
    title: string;
    image_url: string;
    source_url: string;
    sort_order: number;
    products: GuideLookProduct[];
}

export const GUIDE_LOOKS_TTL_MS = 5 * 60 * 1000;
export const GUIDE_LOOKS_PAGE_SIZE = 12;
export const GUIDE_LOOKS_DISK_CACHE_KEY = '@aiw_guide_looks_cache_v1';
const MAX_DISK_CACHE_LOOKS = 24;
const PREFETCH_COVER_LIMIT = 6;
const PREFETCH_CONCURRENCY = 4;

interface GuideLooksCacheEntry {
    items: GuideLook[];
    fetchedAt: number;
    hasMore: boolean;
    page: number;
}

let guideLooksCache: GuideLooksCacheEntry | null = null;
let inflightPage0: Promise<GuideLooksCacheEntry> | null = null;
let inflightNextPage: Promise<GuideLooksCacheEntry> | null = null;

function isGuideLooksFresh(entry: GuideLooksCacheEntry | null): entry is GuideLooksCacheEntry {
    return Boolean(entry && entry.fetchedAt > 0 && Date.now() - entry.fetchedAt < GUIDE_LOOKS_TTL_MS);
}

function isValidGuideLookProduct(value: unknown): value is GuideLookProduct {
    if (!value || typeof value !== 'object') return false;
    const v = value as Record<string, unknown>;
    return (
        typeof v.id === 'string' &&
        typeof v.look_id === 'string' &&
        typeof v.name === 'string' &&
        typeof v.image_url === 'string'
    );
}

function isValidGuideLook(value: unknown): value is GuideLook {
    if (!value || typeof value !== 'object') return false;
    const v = value as Record<string, unknown>;
    return (
        typeof v.id === 'string' &&
        typeof v.brand === 'string' &&
        typeof v.title === 'string' &&
        typeof v.image_url === 'string' &&
        Array.isArray(v.products) &&
        v.products.every(isValidGuideLookProduct)
    );
}

function isSchemaRelationshipError(err: { code?: string; message?: string } | null | undefined): boolean {
    if (!err) return false;
    if (err.code === 'PGRST200' || err.code === 'PGRST201') return true;
    return /relationship|schema cache|foreign key|could not find/i.test(err.message ?? '');
}

function normalizeEmbeddedProducts(rawProducts: unknown): GuideLookProduct[] {
    if (!Array.isArray(rawProducts)) return [];
    return rawProducts
        .filter((p): p is Record<string, unknown> & { is_active?: boolean } =>
            Boolean(p && typeof p === 'object' && (p as { is_active?: boolean }).is_active !== false)
        )
        .map((p) => ({
            id: String(p.id),
            look_id: String(p.look_id),
            name: String(p.name ?? ''),
            category: String(p.category ?? ''),
            image_url: String(p.image_url ?? ''),
            price: typeof p.price === 'number' ? p.price : p.price == null ? null : Number(p.price),
            currency: typeof p.currency === 'string' ? p.currency : null,
            product_url: String(p.product_url ?? ''),
            sort_order: typeof p.sort_order === 'number' ? p.sort_order : 0,
        }))
        .sort((a, b) => a.sort_order - b.sort_order);
}

function prefetchLookCovers(looks: GuideLook[]): void {
    if (typeof ExpoImage?.prefetch !== 'function') return;
    const urls = looks
        .slice(0, PREFETCH_COVER_LIMIT)
        .map((look) => getLookbookCardImageUrl(look.image_url) || look.image_url)
        .filter((u): u is string => typeof u === 'string' && u.startsWith('http'));
    if (urls.length === 0) return;

    void (async () => {
        for (let i = 0; i < urls.length; i += PREFETCH_CONCURRENCY) {
            const batch = urls.slice(i, i + PREFETCH_CONCURRENCY);
            try {
                await ExpoImage.prefetch(batch, 'memory-disk');
            } catch {
                // Best-effort cover pre-decode; never surface prefetch errors.
            }
        }
    })();
}

async function persistGuideLooksToDisk(items: GuideLook[]): Promise<void> {
    try {
        const snapshot = items.slice(0, MAX_DISK_CACHE_LOOKS);
        await AsyncStorage.setItem(GUIDE_LOOKS_DISK_CACHE_KEY, JSON.stringify(snapshot));
    } catch {
        // Non-fatal persistence failure.
    }
}

export async function hydrateGuideLooksFromDisk(): Promise<GuideLook[]> {
    if (guideLooksCache && guideLooksCache.items.length > 0) {
        return guideLooksCache.items;
    }
    try {
        const raw = await AsyncStorage.getItem(GUIDE_LOOKS_DISK_CACHE_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed)) return [];
        const valid = parsed.filter(isValidGuideLook).slice(0, MAX_DISK_CACHE_LOOKS);
        if (valid.length === 0) return [];
        if (!guideLooksCache) {
            guideLooksCache = {
                items: valid,
                fetchedAt: 0, // Stale-while-revalidate: paint immediately, revalidate on mount/prewarm
                hasMore: valid.length >= GUIDE_LOOKS_PAGE_SIZE,
                page: 0,
            };
        }
        return guideLooksCache.items;
    } catch {
        return [];
    }
}

async function fetchGuideLooksPageFromNetwork(page: number): Promise<GuideLook[]> {
    const from = page * GUIDE_LOOKS_PAGE_SIZE;
    const to = from + GUIDE_LOOKS_PAGE_SIZE - 1;

    const { data: embeddedLooks, error: embeddedError } = await supabase
        .from('inspo_looks')
        .select(
            'id, brand, collection_name, title, image_url, source_url, sort_order, products:inspo_look_products(id, look_id, name, category, image_url, price, currency, product_url, sort_order, is_active)'
        )
        .eq('is_active', true)
        .order('sort_order', { ascending: true })
        .range(from, to);

    if (!embeddedError) {
        return (embeddedLooks ?? []).map((look: any) => ({
            id: look.id,
            brand: look.brand,
            collection_name: look.collection_name,
            title: look.title,
            image_url: look.image_url,
            source_url: look.source_url,
            sort_order: look.sort_order,
            products: normalizeEmbeddedProducts(look.products),
        }));
    }

    if (!isSchemaRelationshipError(embeddedError)) {
        throw new Error(embeddedError.message);
    }

    // Fallback to 2-query path only when PostgREST reports a schema/relationship error.
    const { data: looks, error: looksError } = await supabase
        .from('inspo_looks')
        .select('id, brand, collection_name, title, image_url, source_url, sort_order')
        .eq('is_active', true)
        .order('sort_order', { ascending: true })
        .range(from, to);

    if (looksError) {
        throw new Error(looksError.message);
    }

    const lookRows = looks ?? [];
    if (!lookRows.length) return [];

    const { data: products, error: productsError } = await supabase
        .from('inspo_look_products')
        .select('id, look_id, name, category, image_url, price, currency, product_url, sort_order')
        .in(
            'look_id',
            lookRows.map((look: any) => look.id)
        )
        .eq('is_active', true)
        .order('sort_order', { ascending: true });

    if (productsError) {
        throw new Error(productsError.message);
    }

    const productsByLook = new Map<string, GuideLookProduct[]>();
    (products ?? []).forEach((product: GuideLookProduct) => {
        const current = productsByLook.get(product.look_id) ?? [];
        current.push(product);
        productsByLook.set(product.look_id, current);
    });

    return lookRows.map((look: any) => ({
        ...look,
        products: productsByLook.get(look.id) ?? [],
    }));
}

async function loadPage0(): Promise<GuideLooksCacheEntry> {
    if (inflightPage0) return inflightPage0;
    inflightPage0 = (async () => {
        try {
            const pageItems = await fetchGuideLooksPageFromNetwork(0);
            const entry: GuideLooksCacheEntry = {
                items: pageItems,
                fetchedAt: Date.now(),
                hasMore: pageItems.length >= GUIDE_LOOKS_PAGE_SIZE,
                page: 0,
            };
            guideLooksCache = entry;
            void persistGuideLooksToDisk(pageItems);
            prefetchLookCovers(pageItems);
            return entry;
        } finally {
            inflightPage0 = null;
        }
    })();
    return inflightPage0;
}

async function loadNextPage(targetPage: number): Promise<GuideLooksCacheEntry> {
    if (inflightNextPage) return inflightNextPage;
    inflightNextPage = (async () => {
        try {
            const pageItems = await fetchGuideLooksPageFromNetwork(targetPage);
            const existing = guideLooksCache?.items ?? [];
            const seenIds = new Set(existing.map((item) => item.id));
            const merged = [...existing, ...pageItems.filter((item) => !seenIds.has(item.id))];
            const entry: GuideLooksCacheEntry = {
                items: merged,
                fetchedAt: guideLooksCache?.fetchedAt || Date.now(),
                hasMore: pageItems.length >= GUIDE_LOOKS_PAGE_SIZE,
                page: targetPage,
            };
            guideLooksCache = entry;
            void persistGuideLooksToDisk(merged);
            return entry;
        } finally {
            inflightNextPage = null;
        }
    })();
    return inflightNextPage;
}

export async function prefetchGuideLooks(): Promise<GuideLook[]> {
    try {
        if (!guideLooksCache) {
            await hydrateGuideLooksFromDisk();
        }
        if (isGuideLooksFresh(guideLooksCache)) {
            return guideLooksCache.items;
        }
        const entry = await loadPage0();
        return entry.items;
    } catch {
        return guideLooksCache?.items ?? [];
    }
}

export function getCachedGuideLooks(): GuideLook[] {
    return guideLooksCache?.items ?? [];
}

export function __resetGuideLooksCacheForTests(): void {
    guideLooksCache = null;
    inflightPage0 = null;
    inflightNextPage = null;
}

export function useGuideLooks() {
    const [items, setItems] = useState<GuideLook[]>(() => guideLooksCache?.items ?? []);
    const [loading, setLoading] = useState<boolean>(() => !(guideLooksCache && guideLooksCache.items.length > 0));
    const [loadingMore, setLoadingMore] = useState(false);
    const [hasMore, setHasMore] = useState<boolean>(() => guideLooksCache?.hasMore ?? true);
    const [error, setError] = useState<string | null>(null);
    const mountedRef = useRef(true);

    useEffect(() => {
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
        };
    }, []);

    const refresh = useCallback(async (force = false) => {
        if (!force && isGuideLooksFresh(guideLooksCache)) {
            if (mountedRef.current) {
                setItems(guideLooksCache.items);
                setHasMore(guideLooksCache.hasMore);
                setError(null);
                setLoading(false);
            }
            return;
        }

        if (mountedRef.current && !(guideLooksCache && guideLooksCache.items.length > 0)) {
            setLoading(true);
        }

        try {
            const entry = await loadPage0();
            if (mountedRef.current) {
                setItems(entry.items);
                setHasMore(entry.hasMore);
                setError(null);
                setLoading(false);
            }
        } catch (err) {
            if (mountedRef.current) {
                setError(err instanceof Error ? err.message : 'Failed to load guide looks');
                setLoading(false);
            }
        }
    }, []);

    const loadMore = useCallback(async () => {
        if (!guideLooksCache || !guideLooksCache.hasMore || inflightNextPage) {
            return;
        }
        const nextPage = guideLooksCache.page + 1;
        if (mountedRef.current) {
            setLoadingMore(true);
        }
        try {
            const entry = await loadNextPage(nextPage);
            if (mountedRef.current) {
                setItems(entry.items);
                setHasMore(entry.hasMore);
                setLoadingMore(false);
            }
        } catch {
            if (mountedRef.current) {
                setLoadingMore(false);
            }
        }
    }, []);

    useEffect(() => {
        let active = true;
        void (async () => {
            if (!guideLooksCache) {
                const diskItems = await hydrateGuideLooksFromDisk();
                if (active && diskItems.length > 0) {
                    setItems(diskItems);
                    setHasMore(diskItems.length >= GUIDE_LOOKS_PAGE_SIZE);
                    setLoading(false);
                }
            }
            await refresh(false);
        })();
        return () => {
            active = false;
        };
    }, [refresh]);

    return { items, loading, loadingMore, hasMore, error, refresh, loadMore };
}
