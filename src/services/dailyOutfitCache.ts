import { fourSlotOutfitReason } from '../domain/outfitStructure';
import { passesStyleJudge, rejectForClimate, rejectOutfitClimate } from '../../features/outfit-generator/utils/occasionRules';
import { isShopOnlyDeck, type GeneratedOutfit } from './outfitGenerationService';
import { stylist6LookStructureReason } from './stylist6Dev';

export function dailyOutfitCacheKey(userId: string, style: string, occasion: string): string {
    // Older entries may lack authoritative currency. Regenerate instead of guessing units.
    return `daily_ai_outfit_v21_stylist_quality::${encodeURIComponent(userId)}::${encodeURIComponent(style)}::${encodeURIComponent(occasion)}`;
}

export function validatedDailyOutfits(value: unknown, style: string, occasion: string, weather?: { temp: number; condition: string } | null): GeneratedOutfit[] {
    if (!Array.isArray(value)) return [];
    const signatures = new Set<string>();
    return value.filter((outfit): outfit is GeneratedOutfit => {
        if (!outfit) return false;
        const isStylist6 = /^stylist-6-/.test(String(outfit.engineVersion || ''));
        const optionalLayer = isStylist6 || outfit.compositionProtocol === 'optional-layer-v1';
        const isBestMatchFallback = isStylist6 && outfit.fashionDiagnostics?.bestMatchFallback === true;
        const allowSparseWardrobe = isStylist6
            && outfit.fashionDiagnostics?.sparseWardrobePartialSlots === true
            && Array.isArray(outfit.items)
            && outfit.items.every((item: any) => item?.isShopItem === false);
        if (isStylist6) {
            if (stylist6LookStructureReason(outfit.items, { allowSparseWardrobe })) return false;
            if (!isBestMatchFallback) {
                if (outfit.items.some((item: any) => rejectForClimate(item, weather) !== null)) return false;
                if ((!optionalLayer || (weather && typeof weather.temp === 'number' && weather.temp < 18)) && rejectOutfitClimate(outfit.items, weather) !== null) return false;
            }
        } else {
            if (fourSlotOutfitReason(outfit.items, !optionalLayer)) return false;
            if (!passesStyleJudge(outfit.items, style, occasion, weather)) return false;
        }
        if (isShopOnlyDeck(style, occasion) && outfit.items.some((item: any) => item.isShopItem !== true)) return false;
        const signature = outfit.items.map((item: any) => item.id).sort().join('|');
        if (signatures.has(signature)) return false;
        signatures.add(signature);
        return true;
    });
}
