/**
 * Wardrobe Video Analysis — pure utility functions
 * Extracted from WardrobeVideoScreen for testability and reuse.
 */

import { DetectedItem } from './types';
import { mapColorToId } from '../../utils/mappingUtils';

export type ClosetFilterCategory = 'tops' | 'bottoms' | 'shoes' | 'accessories';

export const COLOR_HEX_MAP: Record<string, string> = {
    black: '#1C1C1E',
    white: '#FFFFFF',
    grey: '#8E8E93',
    beige: '#C7B299',
    cream: '#FFFDD0',
    brown: '#8B4513',
    red: '#FF3B30',
    pink: '#FF6B9D',
    orange: '#FF9500',
    yellow: '#FFCC00',
    green: '#34C759',
    teal: '#5AC8FA',
    blue: '#007AFF',
    navy: '#1B2A4A',
    purple: '#AF52DE',
    multicolor: '#FF6B6B',
};

const normalizeHexColor = (hex?: string | null): string | null => {
    if (typeof hex !== 'string') return null;
    const trimmed = hex.trim();
    if (/^#[0-9a-f]{6}$/i.test(trimmed)) return trimmed.toUpperCase();
    if (/^#[0-9a-f]{3}$/i.test(trimmed)) {
        return `#${trimmed[1]}${trimmed[1]}${trimmed[2]}${trimmed[2]}${trimmed[3]}${trimmed[3]}`.toUpperCase();
    }
    return null;
};

/** Resolves an accurate #RRGGBB hex color from an explicit hex or canonical color name. */
export const resolveColorHex = (colorName?: string | null, explicitHex?: string | null): string => {
    const validExplicit = normalizeHexColor(explicitHex);
    if (validExplicit) return validExplicit;
    const raw = (colorName || '').trim();
    if (!raw) return COLOR_HEX_MAP.grey;
    const colorId = mapColorToId(raw);
    return COLOR_HEX_MAP[colorId] ?? COLOR_HEX_MAP.grey;
};

export type WardrobeDbCategory = 'top' | 'bottom' | 'dress' | 'shoes' | 'outerwear' | 'accessory';

/**
 * Resolves a detected garment type and/or AI section to the canonical singular
 * DB category (`clothing_items_category_check`), preserving `'outerwear'` and
 * `'dress'` so downstream Stylist 6 slot matching stays accurate.
 */
export const resolveWardrobeItemCategory = (categoryOrType: string, section?: string): WardrobeDbCategory => {
    const cat = (categoryOrType || '').toLowerCase().trim();
    const sec = (section || '').toLowerCase().trim();

    if (/\b(shoe|shoes|sneaker|sneakers|boot|boots|ankle boot|sandal|sandals|heel|heels|loafer|loafers|slipper|slippers|trainer|trainers|oxford|oxfords|derby|derbies|moccasin|moccasins|mule|mules|pump|pumps|flat|flats|footwear)\b/.test(cat)) {
        return 'shoes';
    }
    if (/\b(trouser|trousers|pant|pants|jean|jeans|short|shorts|skirt|skirts|legging|leggings|chino|chinos|jogger|joggers|slack|slacks|cargo|culotte|culottes|bermuda|bermudas|sweatpants|bottom|bottoms|lower_body|lower-body)\b/.test(cat)) {
        return 'bottom';
    }
    if (/\b(jacket|jackets|coat|coats|blazer|blazers|outerwear|parka|trench|overcoat|windbreaker|puffer|vest|gilet|sport coat|suit jacket)\b/.test(cat)) {
        return 'outerwear';
    }
    if (/\b(bag|bags|backpack|backpacks|tote|totes|purse|purses|clutch|clutches|wallet|wallets|hat|hats|cap|caps|beanie|beanies|scarf|scarves|belt|belts|sunglass|sunglasses|glasses|watch|watches|jewelry|jewellery|necklace|necklaces|bracelet|bracelets|earring|earrings|ring|rings|tie|ties|bowtie|glove|gloves|sock|socks|accessory|accessories)\b/.test(cat)) {
        return 'accessory';
    }
    // Check tops BEFORE dress so "dress shirt" maps to 'top' rather than 'dress'.
    if (/\b(shirt|shirts|t-shirt|tshirt|t-shirt_top|tee|tees|top|tops|blouse|blouses|polo|polos|tank|tanks|camisole|sweater|sweaters|pullover|pullovers|hoodie|hoodies|cardigan|cardigans|sweatshirt|sweatshirts|knit|turtleneck|upper_clothes|upper_body|upper-body)\b/.test(cat)) {
        return 'top';
    }
    if (/\b(dress|dresses|gown|gowns|jumpsuit|jumpsuits|romper|rompers|overalls)\b/.test(cat)) {
        return 'dress';
    }

    if (sec === 'outerwear') return 'outerwear';
    if (sec === 'dresses' || sec === 'dress' || sec === 'full') return 'dress';
    if (sec === 'bottoms' || sec === 'bottom' || sec === 'lower' || sec === 'lower_body' || sec === 'lower-body') return 'bottom';
    if (sec === 'shoes' || sec === 'shoe' || sec === 'feet' || sec === 'footwear') return 'shoes';
    if (sec === 'accessories' || sec === 'accessory') return 'accessory';

    return 'top';
};

/**
 * Maps a detected garment type and/or AI section to the 4 closet filter buckets
 * (`tops`, `bottoms`, `shoes`, `accessories`), keeping outerwear and dresses mapped
 * to `'tops'` for closet filter compatibility while callers retain `subCategory`.
 */
export const mapToClosetCategory = (categoryOrType: string, section?: string): ClosetFilterCategory => {
    const cat = (categoryOrType || '').toLowerCase().trim();
    const sec = (section || '').toLowerCase().trim();

    if (/\b(shoe|shoes|sneaker|sneakers|boot|boots|ankle boot|sandal|sandals|heel|heels|loafer|loafers|slipper|slippers|trainer|trainers|oxford|oxfords|derby|derbies|moccasin|moccasins|mule|mules|pump|pumps|flat|flats|footwear)\b/.test(cat)) {
        return 'shoes';
    }
    if (/\b(trouser|trousers|pant|pants|jean|jeans|short|shorts|skirt|skirts|legging|leggings|chino|chinos|jogger|joggers|slack|slacks|cargo|culotte|culottes|bermuda|bermudas|sweatpants|bottom|bottoms|lower_body|lower-body)\b/.test(cat)) {
        return 'bottoms';
    }
    if (/\b(bag|bags|backpack|backpacks|tote|totes|purse|purses|clutch|clutches|wallet|wallets|hat|hats|cap|caps|beanie|beanies|scarf|scarves|belt|belts|sunglass|sunglasses|glasses|watch|watches|jewelry|jewellery|necklace|necklaces|bracelet|bracelets|earring|earrings|ring|rings|tie|ties|bowtie|glove|gloves|sock|socks|accessory|accessories)\b/.test(cat)) {
        return 'accessories';
    }
    if (/\b(shirt|shirts|t-shirt|tshirt|t-shirt_top|tee|tees|top|tops|blouse|blouses|polo|polos|tank|tanks|camisole|sweater|sweaters|pullover|pullovers|hoodie|hoodies|cardigan|cardigans|sweatshirt|sweatshirts|knit|turtleneck|jacket|jackets|coat|coats|blazer|blazers|outerwear|parka|trench|windbreaker|puffer|vest|gilet|suit|suits|dress|dresses|jumpsuit|romper|overalls|upper_clothes|upper_body|upper-body)\b/.test(cat)) {
        return 'tops';
    }

    if (sec === 'bottoms' || sec === 'bottom' || sec === 'lower' || sec === 'lower_body' || sec === 'lower-body') return 'bottoms';
    if (sec === 'shoes' || sec === 'shoe' || sec === 'feet' || sec === 'footwear') return 'shoes';
    if (sec === 'accessories' || sec === 'accessory') return 'accessories';
    if (sec === 'tops' || sec === 'top' || sec === 'outerwear' || sec === 'dresses' || sec === 'dress' || sec === 'upper' || sec === 'upper_body' || sec === 'upper-body' || sec === 'full') return 'tops';

    return 'tops';
};

export interface ClosetDuplicateCandidate {
    id?: string;
    name?: string;
    category?: string;
    subCategory?: string;
    primaryColor?: string;
    color?: string;
    material?: string;
}

const normalizeGarmentToken = (value?: string | null): string =>
    (value || '')
        .toLowerCase()
        .replace(/[_-]+/g, ' ')
        .replace(/\b(t shirt|tee)\b/g, 'tshirt')
        .replace(/\b(trousers|slacks)\b/g, 'pants')
        .replace(/\b(trainers|running shoes)\b/g, 'sneakers')
        .replace(/\s+/g, ' ')
        .trim();

/**
 * Checks whether a newly digitized item likely duplicates an existing closet item
 * based on closet category, canonical color, and garment sub-type/name overlap.
 */
export const findLikelyClosetDuplicate = (
    item: Pick<DetectedItem, 'itemType' | 'specificType' | 'section' | 'color' | 'material'>,
    existingItems: ReadonlyArray<ClosetDuplicateCandidate>
): ClosetDuplicateCandidate | null => {
    const rawColor = (item.color || '').trim();
    if (!rawColor || rawColor.toLowerCase() === 'unknown') return null;
    const targetColor = mapColorToId(rawColor);
    const targetType = normalizeGarmentToken(item.specificType || item.itemType);
    if (!targetType) return null;
    const targetCategory = mapToClosetCategory(item.itemType, item.section);
    const targetWords = new Set(targetType.split(' ').filter(w => w.length > 2));
    const targetMaterial = (item.material || '').toLowerCase().trim();

    for (const existing of existingItems) {
        const existingColorRaw = (existing.primaryColor || existing.color || '').trim();
        if (!existingColorRaw) continue;
        if (mapColorToId(existingColorRaw) !== targetColor) continue;

        const existingCategory = mapToClosetCategory(existing.subCategory || existing.category || '', existing.category);
        if (existingCategory !== targetCategory) continue;

        const existingType = normalizeGarmentToken(existing.subCategory || existing.name || existing.category);
        if (!existingType) continue;

        const exactOrSub = existingType === targetType || existingType.includes(targetType) || targetType.includes(existingType);
        const existingWords = existingType.split(' ').filter(w => w.length > 2);
        const wordOverlap = existingWords.some(w => targetWords.has(w));
        if (!exactOrSub && !wordOverlap) continue;

        const existingMaterial = (existing.material || '').toLowerCase().trim();
        if (targetMaterial && existingMaterial && targetMaterial !== existingMaterial && !exactOrSub) {
            continue;
        }

        return existing;
    }

    return null;
};

export const CLOTHING_IMAGES: Record<string, string> = {
    'jacket':   'https://images.unsplash.com/photo-1551028719-00167b16eac5?w=400&h=500&fit=crop',
    'denim':    'https://images.unsplash.com/photo-1551028719-00167b16eac5?w=400&h=500&fit=crop',
    'shirt':    'https://images.unsplash.com/photo-1596755094514-f87e34085b2c?w=400&h=500&fit=crop',
    't-shirt':  'https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?w=400&h=500&fit=crop',
    'jeans':    'https://images.unsplash.com/photo-1542272454315-4c01d7abdf4a?w=400&h=500&fit=crop',
    'pants':    'https://images.unsplash.com/photo-1624378439575-d8705ad7ae80?w=400&h=500&fit=crop',
    'dress':    'https://images.unsplash.com/photo-1595777457583-95e059d581b8?w=400&h=500&fit=crop',
    'sweater':  'https://images.unsplash.com/photo-1434389677669-e08b4cac3105?w=400&h=500&fit=crop',
    'hoodie':   'https://images.unsplash.com/photo-1556821840-3a63f95609a7?w=400&h=500&fit=crop',
    'coat':     'https://images.unsplash.com/photo-1539533018447-63fcce2678e3?w=400&h=500&fit=crop',
    'shoes':    'https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=400&h=500&fit=crop',
    'sneakers': 'https://images.unsplash.com/photo-1460353581641-37baddab0fa2?w=400&h=500&fit=crop',
};

const CATEGORY_DISPLAY_MAP: Record<string, string> = {
    'upper_clothes': 'Top',
    'left_shoe': 'Shoes',
    'right_shoe': 'Shoes',
    'pants': 'Pants',
    'dress pants': 'Dress Pants',
    'dress_pants': 'Dress Pants',
    'chinos': 'Chinos',
    'jeans': 'Jeans',
    'skinny jeans': 'Skinny Jeans',
    'joggers': 'Joggers',
    't-shirt': 'T-Shirt',
    'tshirt': 'T-Shirt',
    'sport coat': 'Sport Coat',
    'sport_coat': 'Sport Coat',
    'blazer': 'Blazer',
    'denim jacket': 'Denim Jacket',
    'leather jacket': 'Leather Jacket',
    'cardigan': 'Cardigan',
    'sweater': 'Sweater',
    'hoodie': 'Hoodie',
    'sneakers': 'Sneakers',
    'running shoes': 'Running Shoes',
    'dress shoes': 'Dress Shoes',
    'boots': 'Boots',
    'loafers': 'Loafers',
};

/** Converts a raw category string to a human-readable display name. */
export const formatCategoryName = (category: string): string => {
    if (!category) return 'Clothing';
    const lower = category.toLowerCase();
    if (CATEGORY_DISPLAY_MAP[lower]) return CATEGORY_DISPLAY_MAP[lower];
    return category
        .split('_')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ');
};

/** Returns the body position for a given clothing category. */
export const getItemPosition = (category: string): string => {
    const cat = (category || '').toLowerCase();
    if (['shirt', 'blouse', 'sweater', 'jacket', 'coat', 'top', 't-shirt', 'hoodie',
        'upper-clothes', 'cardigan', 'polo', 'tank'].some(u => cat.includes(u))) return 'upper';
    if (['pants', 'jeans', 'shorts', 'skirt', 'trousers', 'leggings'].some(l => cat.includes(l))) return 'lower';
    if (['dress', 'jumpsuit', 'romper', 'overalls', 'suit'].some(f => cat.includes(f))) return 'full';
    if (['shoe', 'boot', 'sneaker', 'sandal', 'heel', 'loafer', 'slipper'].some(f => cat.includes(f))) return 'feet';
    if (['bag', 'hat', 'scarf', 'belt', 'watch', 'glasses', 'sunglasses'].some(a => cat.includes(a))) return 'accessory';
    return 'upper';
};

/** Returns a fallback stock image URL for a given item type. */
export const getClothingFallbackImage = (itemType: string): string => {
    const type = itemType.toLowerCase();
    for (const [key, url] of Object.entries(CLOTHING_IMAGES)) {
        if (type.includes(key)) return url;
    }
    return 'https://images.unsplash.com/photo-1489987707025-afc232f7ea0f?w=400&h=500&fit=crop';
};

/** Calculates Intersection over Union for two bounding boxes [x, y, w, h]. */
const iou = (box1: number[] | undefined, box2: number[] | undefined): number => {
    if (!box1 || !box2 || box1.length < 4 || box2.length < 4) return 0;
    const [x1, y1, w1, h1] = box1;
    const [x2, y2, w2, h2] = box2;
    const xi1 = Math.max(x1, x2);
    const yi1 = Math.max(y1, y2);
    const xi2 = Math.min(x1 + w1, x2 + w2);
    const yi2 = Math.min(y1 + h1, y2 + h2);
    if (xi2 <= xi1 || yi2 <= yi1) return 0;
    const inter = (xi2 - xi1) * (yi2 - yi1);
    const union = w1 * h1 + w2 * h2 - inter;
    return union > 0 ? inter / union : 0;
};

/**
 * Removes duplicate items detected in the same frame with overlapping bounding boxes.
 * Items from different frames are preserved (they represent different outfits).
 */
export const deduplicateItems = (items: DetectedItem[]): DetectedItem[] => {
    if (items.length <= 1) return items;
    const sorted = [...items].sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
    const unique: DetectedItem[] = [];
    for (const item of sorted) {
        let isDuplicate = false;
        const itemType = (item.itemType || item.specificType || '').toLowerCase();
        const itemFrame = item.frameIndex || 0;
        for (const existing of unique) {
            const existingType = (existing.itemType || existing.specificType || '').toLowerCase();
            const existingFrame = existing.frameIndex || 0;
            if (itemFrame !== existingFrame) continue;
            const sameCategory =
                (itemType.includes('shirt') && existingType.includes('shirt')) ||
                (itemType.includes('pants') && existingType.includes('pants')) ||
                (itemType.includes('jeans') && existingType.includes('jeans')) ||
                (itemType.includes('shoe') && existingType.includes('shoe')) ||
                (itemType.includes('jacket') && existingType.includes('jacket')) ||
                (itemType.includes('sweater') && existingType.includes('sweater')) ||
                (itemType === existingType);
            if (sameCategory && item.bbox && existing.bbox && iou(item.bbox, existing.bbox) > 0.5) {
                isDuplicate = true;
                break;
            }
        }
        if (!isDuplicate) unique.push(item);
    }
    return unique;
};

/**
 * Merges left/right shoe detections into a single Shoes item,
 * preserving the specificType for display.
 */
export const mergeShoeCategories = (items: DetectedItem[]): DetectedItem[] => {
    const shoeItems: DetectedItem[] = [];
    const otherItems: DetectedItem[] = [];
    items.forEach(item => {
        const cat = (item.itemType || '').toLowerCase();
        if (cat.includes('shoe') || cat.includes('left_shoe') || cat.includes('right_shoe') ||
            cat.includes('sneaker') || cat.includes('boot') || cat.includes('sandal') || cat.includes('loafer')) {
            shoeItems.push(item);
        } else {
            otherItems.push(item);
        }
    });
    if (shoeItems.length > 0) {
        const firstShoe = shoeItems[0];
        let shoeDisplayName = 'Shoes';
        if (firstShoe.specificType) {
            shoeDisplayName = formatCategoryName(firstShoe.specificType);
        } else if (firstShoe.itemType && !firstShoe.itemType.toLowerCase().includes('shoe')) {
            shoeDisplayName = firstShoe.itemType;
        }
        otherItems.push({
            itemType: shoeDisplayName,
            specificType: firstShoe.specificType,
            color: firstShoe.color || 'Unknown',
            style: 'Casual',
            description: `${firstShoe.color || ''} ${shoeDisplayName}`.trim(),
            position: 'feet',
            confidence: firstShoe.confidence,
            bbox: firstShoe.bbox,
            colorHex: resolveColorHex(firstShoe.color, firstShoe.colorHex),
        });
    }
    return otherItems;
};
