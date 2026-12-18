import { Config } from '../config/env';

const SUPABASE_URL = Config.supabase.url;

interface OptimizeOptions {
    width?: number;
    height?: number;
    quality?: number;
}

const IMWIDTH_HOSTS = new Set([
    'image.hm.com',
    'media.arket.com',
    'media.cos.com',
]);

const CLOUDINARY_UPLOAD_PREFIX = '/image/upload/';
const CLOUDINARY_TRANSFORM_TOKEN =
    '(?:c|w|h|q|f|b|g|e|t|r|l|u|o|x|y|z|a|dpr|ar|fl|bo|co|cs|dn|if|pg)_[^/,]+';
const CLOUDINARY_TRANSFORM_SEGMENT_RE = new RegExp(
    `^${CLOUDINARY_TRANSFORM_TOKEN}(?:,${CLOUDINARY_TRANSFORM_TOKEN})*$`,
    'i'
);

/**
 * Insert or lower a Cloudinary transformation segment inside `/image/upload/...`
 * without duplicating transforms or upscaling an already-smaller `w_` param.
 */
function optimizeCloudinaryUploadPath(pathname: string, width: number): string | null {
    const idx = pathname.indexOf(CLOUDINARY_UPLOAD_PREFIX);
    if (idx === -1) return null;
    const prefix = pathname.slice(0, idx + CLOUDINARY_UPLOAD_PREFIX.length);
    const rest = pathname.slice(idx + CLOUDINARY_UPLOAD_PREFIX.length);
    if (!rest) return null;

    const segments = rest.split('/');
    const first = segments[0];

    if (!/^v\d+$/i.test(first) && CLOUDINARY_TRANSFORM_SEGMENT_RE.test(first)) {
        const wMatch = first.match(/(?:^|,)w_(\d+)(?:,|$)/i);
        if (wMatch) {
            const existingW = Number.parseInt(wMatch[1], 10);
            if (Number.isSafeInteger(existingW) && existingW <= width) {
                return pathname;
            }
            segments[0] = first.replace(/(^|,)w_\d+(?=,|$)/i, `$1w_${width}`);
            return `${prefix}${segments.join('/')}`;
        }
        segments[0] = `c_limit,w_${width},${first}`;
        return `${prefix}${segments.join('/')}`;
    }

    return `${prefix}c_limit,w_${width},q_auto,f_auto/${rest}`;
}

/**
 * Check if a URL is a Supabase Storage URL (from this project).
 */
export function isSupabaseStorageUrl(url: string): boolean {
    if (!url || !url.startsWith('http')) return false;
    if (!SUPABASE_URL || SUPABASE_URL.includes('placeholder')) return false;
    return url.includes(SUPABASE_URL) && url.includes('/storage/v1/object/public/');
}

/**
 * Check if a URL is an Unsplash image.
 */
export function isUnsplashUrl(url: string): boolean {
    return typeof url === 'string' && url.includes('images.unsplash.com');
}

function parsePositiveInt(value: string | null): number | null {
    if (!value || !/^\d+$/.test(value.trim())) return null;
    const parsed = Number.parseInt(value.trim(), 10);
    return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null;
}

/**
 * Set a width query parameter only when absent or when lowering an existing
 * larger width (never upscales a smaller existing width).
 */
function setLowerWidthParam(
    params: URLSearchParams,
    key: string,
    targetWidth: number
): { changed: boolean; prevWidth: number | null } {
    if (params.has(key)) {
        const prevWidth = parsePositiveInt(params.get(key));
        if (prevWidth === null || prevWidth <= targetWidth) {
            return { changed: false, prevWidth };
        }
        params.set(key, String(targetWidth));
        return { changed: true, prevWidth };
    }
    params.set(key, String(targetWidth));
    return { changed: true, prevWidth: null };
}

/**
 * Lower an existing quality param, or set it when `onlyIfPresent` is false.
 * Never raises an already-lower quality param.
 */
function setLowerQualityParam(
    params: URLSearchParams,
    key: string,
    targetQuality: number,
    onlyIfPresent: boolean
): void {
    if (params.has(key)) {
        const prevQuality = parsePositiveInt(params.get(key));
        if (prevQuality !== null && prevQuality > targetQuality) {
            params.set(key, String(targetQuality));
        }
        return;
    }
    if (!onlyIfPresent) {
        params.set(key, String(targetQuality));
    }
}

/**
 * Proportionally scale a paired height parameter when width was lowered so
 * aspect-ratio fit/crop modes remain accurate.
 */
function scaleHeightProportionally(
    params: URLSearchParams,
    heightKey: string,
    prevWidth: number | null,
    targetWidth: number
): void {
    if (prevWidth === null || prevWidth <= targetWidth || !params.has(heightKey)) return;
    const prevHeight = parsePositiveInt(params.get(heightKey));
    if (prevHeight === null) return;
    const nextHeight = Math.max(1, Math.round((prevHeight * targetWidth) / prevWidth));
    params.set(heightKey, String(nextHeight));
}

/**
 * Repair malformed Inditex/Zara URLs where query params were glued onto the
 * file extension with `&` instead of `?` (e.g. `.../photo.jpg&w=1024`).
 */
export function repairGluedQuerySeparator(url: string): string {
    if (url.includes('?')) return url;
    return url.replace(/(\.(?:jpe?g|png|webp|avif|gif))&(?=[^&=]+=)/i, '$1?');
}

/**
 * Apply zero-cost, CDN-native resizing parameters for verified merchant CDNs
 * that return HTTP 200 with smaller payloads.
 *
 * Rules:
 * - Never alters Supabase `/storage/v1/object/` or `/storage/v1/render/image/`
 *   URLs (paid Supabase Image Transformations are not used).
 * - Uses query parameters for query-capable CDNs and Cloudinary `/image/upload/`
 *   path transforms for `assets-cf.armani.com`; `normalizeCatalogImageKey` and
 *   `productImageKey` strip both so catalog deduplication/provenance stay invariant.
 * - Never upscales an image whose URL already specifies a smaller width.
 * - Unknown / unverified hosts are returned unchanged.
 */
export function getOptimizedImageUrl(
    url: string | undefined | null,
    options: OptimizeOptions = {}
): string {
    if (!url) return '';
    const trimmed = url.trim();
    if (!trimmed) return '';
    if (!/^https?:\/\//i.test(trimmed)) return trimmed;

    const width = Math.max(1, Math.round(options.width ?? 400));
    const quality = Math.max(1, Math.min(100, Math.round(options.quality ?? 80)));

    // Supabase Storage URLs — return as-is (paid render endpoint unavailable;
    // plain `/storage/v1/object/` URLs ignore or reject query params).
    if (
        isSupabaseStorageUrl(trimmed) ||
        trimmed.includes('/storage/v1/object/') ||
        trimmed.includes('/storage/v1/render/image/')
    ) {
        return trimmed;
    }

    const candidate =
        trimmed.includes('static.zara.net') || trimmed.includes('static.massimodutti.net')
            ? repairGluedQuerySeparator(trimmed)
            : trimmed;

    let parsed: URL;
    try {
        parsed = new URL(candidate);
    } catch {
        return trimmed;
    }

    const host = parsed.hostname.toLowerCase();
    const pathname = parsed.pathname;

    // Unsplash — lower w= when larger than requested, scale paired h=, lower/set q=, add auto=format
    if (host === 'images.unsplash.com') {
        const { changed, prevWidth } = setLowerWidthParam(parsed.searchParams, 'w', width);
        if (changed) {
            scaleHeightProportionally(parsed.searchParams, 'h', prevWidth, width);
        }
        setLowerQualityParam(parsed.searchParams, 'q', quality, false);
        if (!parsed.searchParams.has('auto')) {
            parsed.searchParams.set('auto', 'format');
        }
        return parsed.toString();
    }

    // Zara (Inditex CDN) — supports ?w= and ?f=auto (WebP negotiation)
    if (host === 'static.zara.net') {
        setLowerWidthParam(parsed.searchParams, 'w', width);
        if (!parsed.searchParams.has('f')) {
            parsed.searchParams.set('f', 'auto');
        }
        return parsed.toString();
    }

    // Massimo Dutti (Inditex CDN) — supports ?w= (ignores imwidth/width)
    if (host === 'static.massimodutti.net') {
        setLowerWidthParam(parsed.searchParams, 'w', width);
        return parsed.toString();
    }

    // Shopify CDN — supports ?width= (preserves ?v= cache-buster)
    if (
        host === 'cdn.shopify.com' ||
        pathname.includes('/cdn/shop/files/') ||
        pathname.includes('/cdn/shop/products/')
    ) {
        setLowerWidthParam(parsed.searchParams, 'width', width);
        return parsed.toString();
    }

    // VTEX Assets (*.vtexassets.com) — file-manager-graphql & /arquivos/ids/
    if (host.endsWith('.vtexassets.com')) {
        if (pathname.includes('/assets/vtex.file-manager-graphql/images/')) {
            setLowerWidthParam(parsed.searchParams, 'width', width);
            parsed.searchParams.set('aspect', 'true');
            return parsed.toString();
        }
        const vtexIdMatch = pathname.match(/\/arquivos\/ids\/(\d+)(?:-(\d+)-auto)?\//);
        if (vtexIdMatch) {
            const existingWidth = vtexIdMatch[2] ? Number.parseInt(vtexIdMatch[2], 10) : null;
            if (existingWidth === null || !Number.isSafeInteger(existingWidth) || existingWidth > width) {
                parsed.pathname = pathname.replace(
                    /\/arquivos\/ids\/(\d+)(?:-(\d+)-auto)?\//,
                    `/arquivos/ids/$1-${width}-auto/`
                );
            }
            return parsed.toString();
        }
    }

    // Asket Editorial Images (www.asket.com/images/)
    if (host === 'www.asket.com' && pathname.startsWith('/images/')) {
        setLowerWidthParam(parsed.searchParams, 'w', width);
        setLowerQualityParam(parsed.searchParams, 'q', quality, false);
        if (!parsed.searchParams.has('auto')) {
            parsed.searchParams.set('auto', 'format');
        }
        return parsed.toString();
    }

    // Armani (Cloudinary behind CloudFront) — ignores query params, requires
    // `/image/upload/c_limit,w_<width>,q_auto,f_auto/...` path transforms.
    if (host === 'assets-cf.armani.com' && pathname.includes(CLOUDINARY_UPLOAD_PREFIX)) {
        const nextPath = optimizeCloudinaryUploadPath(pathname, width);
        if (nextPath && nextPath !== pathname) {
            parsed.pathname = nextPath;
            return parsed.toString();
        }
        return trimmed;
    }

    // Uniqlo CDN — supports ?width= only (adding quality= breaks WebP negotiation)
    if (host === 'image.uniqlo.com') {
        setLowerWidthParam(parsed.searchParams, 'width', width);
        return parsed.toString();
    }

    // Salesforce Commerce Cloud (SFCC) Dynamic Imaging Service (/dw/image/v2/)
    // Covers gant.com, images.selected.com, www.charlestyrwhitt.com,
    // images.hackett.com, www.johnstonmurphy.com, www.converse.com,
    // dis.patagonia.com, ecdn.speedsize.com/.../dw/image/v2/, imagena1.lacoste.com
    if (pathname.includes('/dw/image/v2/')) {
        if (parsed.searchParams.has('imwidth')) {
            setLowerWidthParam(parsed.searchParams, 'imwidth', width);
        } else {
            const { changed, prevWidth } = setLowerWidthParam(parsed.searchParams, 'sw', width);
            if (changed) {
                scaleHeightProportionally(parsed.searchParams, 'sh', prevWidth, width);
            }
            setLowerQualityParam(parsed.searchParams, 'q', quality, true);
        }
        return parsed.toString();
    }

    // H&M Group CDNs (H&M, Arket, COS) — support ?imwidth=
    if (IMWIDTH_HOSTS.has(host)) {
        setLowerWidthParam(parsed.searchParams, 'imwidth', width);
        return parsed.toString();
    }

    // Mango Scene7 — supports ?wid=
    if (host === 'media.mango.com' && pathname.startsWith('/is/image/')) {
        setLowerWidthParam(parsed.searchParams, 'wid', width);
        return parsed.toString();
    }

    // J.Crew Scene7 — supports ?wid= & ?hei=
    if (host === 'www.jcrew.com' && pathname.startsWith('/s7-img-facade/')) {
        const { changed, prevWidth } = setLowerWidthParam(parsed.searchParams, 'wid', width);
        if (changed) {
            scaleHeightProportionally(parsed.searchParams, 'hei', prevWidth, width);
        }
        return parsed.toString();
    }

    // DK Company (Imgix) — supports ?w=
    if (host === 'images.dkcompanyshop.com') {
        setLowerWidthParam(parsed.searchParams, 'w', width);
        return parsed.toString();
    }

    // Jack & Jones — supports ?width= & ?quality=
    if (host === 'images.jackjones.com') {
        setLowerWidthParam(parsed.searchParams, 'width', width);
        setLowerQualityParam(parsed.searchParams, 'quality', quality, true);
        return parsed.toString();
    }

    // External / unverified URLs — return as-is
    return trimmed;
}

/**
 * Get a small thumbnail URL suitable for grid/list cards.
 */
export function getThumbnailUrl(url: string | undefined | null): string {
    return getOptimizedImageUrl(url, { width: 300, height: 400, quality: 75 });
}

/**
 * Get a medium image URL suitable for detail/capsule views.
 */
export function getMediumImageUrl(url: string | undefined | null): string {
    return getOptimizedImageUrl(url, { width: 600, height: 800, quality: 80 });
}

/**
 * Get a small avatar/mini image URL.
 */
export function getMiniImageUrl(url: string | undefined | null): string {
    return getOptimizedImageUrl(url, { width: 150, height: 150, quality: 70 });
}

/**
 * Get a 3x Retina lookbook card image URL (540x720 @ q=82) for 175pt cards.
 */
export function getLookbookCardImageUrl(url: string | undefined | null): string {
    return getOptimizedImageUrl(url, { width: 540, height: 720, quality: 82 });
}
