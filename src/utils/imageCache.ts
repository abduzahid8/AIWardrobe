import { useState, useEffect } from 'react';
import { ExpoImage } from '../components/MediaImage';

const MAX_CACHE_ENTRIES = 200;
const PREFETCH_TIMEOUT_MS = 5000;
const PREFETCH_CONCURRENCY = 6;

/**
 * Lightweight in-memory LRU prefetch tracker delegating actual memory/disk
 * HTTP caching to `expo-image`. Intentionally avoids AsyncStorage persistence
 * so catalog/photo URLs never bloat local storage.
 */
class ImageCacheManager {
    private entries = new Map<string, number>();

    async initialize(): Promise<void> {
        // No-op: expo-image manages its own ephemeral memory/disk cache.
    }

    private touch(uri: string): void {
        if (this.entries.has(uri)) {
            this.entries.delete(uri);
        } else if (this.entries.size >= MAX_CACHE_ENTRIES) {
            const oldest = this.entries.keys().next().value;
            if (oldest !== undefined) {
                this.entries.delete(oldest);
            }
        }
        this.entries.set(uri, Date.now());
    }

    has(uri: string): boolean {
        return this.entries.has(uri);
    }

    async getCachedImage(uri: string): Promise<string> {
        if (!uri || !uri.startsWith('http')) return uri;

        if (this.entries.has(uri)) {
            this.touch(uri);
            return uri;
        }

        this.touch(uri);
        // Prefetch via expo-image memory-disk cache (fire-and-forget so
        // scroll/render never blocks on network).
        void this.prefetchImage(uri);
        return uri;
    }

    private async prefetchImage(uri: string): Promise<void> {
        let timer: ReturnType<typeof setTimeout> | undefined;
        try {
            await Promise.race([
                ExpoImage.prefetch(uri, 'memory-disk'),
                new Promise<void>((resolve) => {
                    timer = setTimeout(resolve, PREFETCH_TIMEOUT_MS);
                }),
            ]);
        } catch {
            this.entries.delete(uri);
        } finally {
            if (timer !== undefined) clearTimeout(timer);
        }
    }

    async clearCache(): Promise<void> {
        this.entries.clear();
    }

    getCacheStats(): { count: number } {
        return {
            count: this.entries.size,
        };
    }

    // Prefetch multiple images with bounded concurrency so a grid mount
    // never floods the network or JS thread.
    async prefetch(uris: string[]): Promise<void> {
        const queue = [...new Set(uris.filter((u): u is string => Boolean(u && u.startsWith('http'))))];
        if (queue.length === 0) return;

        const workers = Array.from({ length: Math.min(PREFETCH_CONCURRENCY, queue.length) }, async () => {
            while (queue.length > 0) {
                const uri = queue.shift();
                if (!uri) break;
                if (this.entries.has(uri)) {
                    this.touch(uri);
                    continue;
                }
                this.touch(uri);
                await this.prefetchImage(uri);
            }
        });
        await Promise.all(workers);
    }
}

// Singleton instance
export const imageCache = new ImageCacheManager();

// Helper function for components
export const getCachedImageUri = async (uri: string): Promise<string> => {
    if (!uri || !uri.startsWith('http')) return uri;
    return imageCache.getCachedImage(uri);
};

// React hook for cached images
export const useCachedImage = (uri: string): { cachedUri: string; loading: boolean } => {
    const isRemote = Boolean(uri && uri.startsWith('http'));
    const [cachedUri, setCachedUri] = useState(uri);
    const [loading, setLoading] = useState(() => isRemote && !imageCache.has(uri));

    useEffect(() => {
        let mounted = true;

        if (!uri || !uri.startsWith('http')) {
            setCachedUri(uri);
            setLoading(false);
            return;
        }

        if (imageCache.has(uri)) {
            setCachedUri(uri);
            setLoading(false);
            return;
        }

        setLoading(true);
        imageCache.getCachedImage(uri)
            .then((cached) => {
                if (mounted) setCachedUri(cached);
            })
            .catch(() => {
                if (mounted) setCachedUri(uri);
            })
            .finally(() => {
                if (mounted) setLoading(false);
            });

        return () => {
            mounted = false;
        };
    }, [uri]);

    return { cachedUri, loading };
};

export default imageCache;
