/**
 * tabPrewarmService — eliminates first-visit tab freezes.
 *
 * Tabs are lazy: each screen mounts (and pays its full cold cost — Supabase
 * queries, O(n²) diversification, collage resolution, image decode) the first
 * time the user opens it. After that, module caches + the native image cache
 * make revisits instant — which is exactly the reported symptom: "freezes
 * when switching pages the first time, smooth after".
 *
 * This service warms those caches on idle AFTER Home is interactive:
 *   1. Data: Inspo's `all|outfits` catalog page (Home already fetches
 *      `all|all`), featured capsules, guide hero row.
 *   2. Images: above-the-fold thumbnails for Closet + Inspo via
 *      expo-image prefetch (same memory-disk policy CachedImage reads).
 *
 * Everything is staggered, fire-and-forget, and never throws. One run per
 * app launch — caches have their own TTLs and refresh silently afterwards.
 */


import { getCachedGuideContent, loadGuideContent } from './guideContent';
import {
    prefetchShopCatalog,
    getCachedShopCatalog,
} from '../../hooks/useShopCatalog';
import {
    prefetchFeaturedCapsules,
    getCachedFeaturedCapsules,
} from '../../hooks/useFeaturedCapsules';
import {
    prefetchGuideLooks,
    getCachedGuideLooks,
} from '../../hooks/useGuideLooks';
import useAuthStore from '../../store/auth';
import { authEvents } from '../../store/authEvents';
import useBodyProfileStore, { selectActiveMannequinSpec } from '../../store/bodyProfileStore';
import useWardrobeStore from '../../store/wardrobeStore';
import { createLogger } from '../utils/logger';
import { ExpoImage } from '../components/MediaImage';
import { loadStylistCatalogInventory } from './stylistCatalogInventory';
import { wardrobeMediaReference } from './wardrobeMedia';
import { compactClothingImage } from '../utils/closetItem';
import { getThumbnailUrl, getLookbookCardImageUrl } from '../utils/imageUrl';
import { prefetchMannequinViews } from './mannequinService';
import { validSpec } from './mannequinFit';


const logger = createLogger('TabPrewarm');

const MAX_PREWARM_IMAGES = 24;
const PREFETCH_BATCH_SIZE = 6;

let dataPrewarmed = false;
let imagesPrewarmed = false;

authEvents.onLogout(() => {
    dataPrewarmed = false;
    imagesPrewarmed = false;
});

/** Reset internal one-shot flags (for unit tests). */
export function __resetTabPrewarmForTests(): void {
    dataPrewarmed = false;
    imagesPrewarmed = false;
}

const isValidImageUrl = (v: unknown): v is string =>
    typeof v === 'string' && v.length > 0 && v.startsWith('http');

/** InspoScreen checks this before firing its own `guide_page` query. */
export function getPrewarmedGuideHero() {
    return getCachedGuideContent();
}

async function prewarmGuideHero(): Promise<void> {
    try { await loadGuideContent(); } catch { /* The guide retries when opened. */ }
}

function getActiveAuthenticatedMannequinBucketId(): string | null {
    const authState = useAuthStore.getState();
    const session = authState.session;
    const isAuthed = Boolean(
        authState.isAuthenticated &&
        session?.user?.id &&
        session.access_token &&
        authEvents.canApplyToUser(session.user.id)
    );
    if (!isAuthed) return null;
    const spec = selectActiveMannequinSpec(useBodyProfileStore.getState());
    return spec && validSpec(spec) ? spec.mannequinBucketId : null;
}

async function prewarmImages(): Promise<void> {
    try {
        const authState = useAuthStore.getState();
        const session = authState.session;
        const isAuthed = Boolean(
            authState.isAuthenticated &&
            session?.user?.id &&
            session.access_token &&
            authEvents.canApplyToUser(session.user.id)
        );
        const currentUserId = isAuthed ? session!.user.id : null;
        const authRevision = authEvents.getRevision();

        const urls: string[] = [];
        const seen = new Set<string>();
        const push = (raw: unknown, useLookbookCard = false) => {
            if (urls.length >= MAX_PREWARM_IMAGES) return;
            if (!isValidImageUrl(raw)) return;
            const isPrivateWardrobe = Boolean(wardrobeMediaReference(raw));
            if (isPrivateWardrobe && !isAuthed) return;
            const normalized = isPrivateWardrobe
                ? raw
                : useLookbookCard
                  ? (getLookbookCardImageUrl(raw) || raw)
                  : (getThumbnailUrl(raw) || raw);
            if (!isValidImageUrl(normalized) || seen.has(normalized)) return;
            seen.add(normalized);
            urls.push(normalized);
        };

        // Guide lookbook covers first — painted on Frame 1 when Inspo opens.
        for (const look of getCachedGuideLooks().slice(0, 6)) {
            push(look?.image_url, true);
        }

        // Closet grid — first cells the user sees (only when authenticated & owner-matched).
        if (isAuthed && currentUserId) {
            for (const item of useWardrobeStore.getState().items.slice(0, 8)) {
                if (item.userId && item.userId !== currentUserId) continue;
                push(compactClothingImage(item as any));
            }
        }

        // Home + Inspo discovery shop grid head (matches useShopCatalog({ discovery: true })).
        for (const item of getCachedShopCatalog({ category: 'all', source: 'all', discovery: true }).slice(0, 8)) {
            push((item as any)?.imageUrl);
        }
        for (const cat of ['tops', 'bottoms', 'shoes'] as const) {
            for (const item of getCachedShopCatalog({ category: cat, source: 'all', discovery: true }).slice(0, 4)) {
                push((item as any)?.imageUrl);
            }
        }
        // Featured capsules + guide hero.
        for (const capsule of getCachedFeaturedCapsules().slice(0, 4)) {
            push(capsule?.imageUrl);
        }
        const guideHero = getCachedGuideContent()?.hero_image_url;
        if (guideHero) push(guideHero);

        if (urls.length === 0) return;

        // Prefetch in bounded concurrency batches (6 at a time) so we never
        // flood the network. ExpoImage.prefetch routes through MediaImage.tsx
        // (prefetchMediaImages) for owner-isolated auth headers.
        let prefetchedCount = 0;
        for (let i = 0; i < urls.length; i += PREFETCH_BATCH_SIZE) {
            let batch = urls.slice(i, i + PREFETCH_BATCH_SIZE);
            if (authEvents.getRevision() !== authRevision) {
                batch = batch.filter((u) => !wardrobeMediaReference(u));
            }
            if (batch.length === 0) continue;
            await ExpoImage.prefetch(batch, 'memory-disk');
            prefetchedCount += batch.length;
        }
        logger.debug('Prewarmed images', { count: prefetchedCount });
    } catch (err) {
        logger.warn('Image prewarm skipped', err);
    }
}

const delay = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Warm all non-Home tab caches. Call once, deferred shortly after first
 * frame (RootNavigator schedules it ~600ms after app-ready). Safe to call
 * repeatedly — subsequent calls are no-ops.
 */
export async function prewarmTabs(): Promise<void> {
    if (dataPrewarmed && imagesPrewarmed) return;

    // The stylist's balanced inventory is independent of the generic shop page.
    // Start it before navigation so verified categories are ready on first open.
    void loadStylistCatalogInventory().catch(() => {});

    try {
        // Step 1: data — parallel small queries, one flight each.
        // (May already be warm via Home or on-press prewarm — prefetchers dedupe/no-op.)
        if (!dataPrewarmed) {
            dataPrewarmed = true;
            const bucketId = getActiveAuthenticatedMannequinBucketId();
            if (bucketId) {
                void prefetchMannequinViews(bucketId);
            }
            await Promise.all([
                prefetchGuideLooks(),
                prefetchShopCatalog({ category: 'all', source: 'all', discovery: true }),
                prefetchShopCatalog({ category: 'tops', source: 'all', discovery: true }),
                prefetchShopCatalog({ category: 'bottoms', source: 'all', discovery: true }),
                prefetchShopCatalog({ category: 'shoes', source: 'all', discovery: true }),
                prefetchFeaturedCapsules(),
                prewarmGuideHero(),
            ]);
            logger.debug('Tab data prewarmed');
        }

        // Step 2: images — shortly after data lands, off the critical path.
        if (!imagesPrewarmed) {
            imagesPrewarmed = true;
            await delay(300);
            await prewarmImages();
        }
    } catch (err) {
        logger.warn('Tab prewarm skipped', err);
    }
}

/**
 * Per-tab head-start, called from the tab bar onPress BEFORE navigate, so
 * the destination's data fetch is already in flight during the 50ms mount
 * defer + transition. Covers users who tap a tab before the idle prewarm
 * above has run (the usual case in the first seconds after launch).
 * Data only — no image storm, never throws, never blocks the press.
 */
export function prewarmTab(routeName: string): void {
    try {
        if (routeName === 'Inspo') {
            dataPrewarmed = true;
            void prefetchGuideLooks();
            void prefetchShopCatalog({ category: 'tops', source: 'all', discovery: true });
            void prefetchShopCatalog({ category: 'bottoms', source: 'all', discovery: true });
            void prefetchShopCatalog({ category: 'shoes', source: 'all', discovery: true });
            void prefetchFeaturedCapsules();
            void prewarmGuideHero();
        } else if (routeName === 'Profile') {
            const bucketId = getActiveAuthenticatedMannequinBucketId();
            if (bucketId) {
                void prefetchMannequinViews(bucketId);
            }
        }
        // Closet is store-driven (wardrobe already loaded at
        // startup) — nothing to fetch; its first-paint cost is render,
        // handled by progressive rendering + memoization in the screens.
    } catch {
        // Never break a tab press.
    }
}
