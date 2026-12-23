// Experimental catalog/wardrobe recommendation path. Callers own inventory,
// permission and provider admission. Local styling never requires image upload.
import { shortlistRetrievalDeck, evaluateVisualShortlist, selectVisualDeck, independentOutfitDirection, outerwearArchetype } from './prototype.mjs';
import { sourceBoundCompositionPool, sourceVerifyComposedOutfits } from './sku_composer_ai.mjs';
import { MAX_VISUAL_CANDIDATES, verifiedAvoidColors } from './visual_critic_hosted.mjs';
import { baseProductId } from './catalog_adapter.mjs';
import { describeGarment, prepareGarment } from '../../src/domain/garmentDescriptor.ts';
import { currentVisual, confidentVisual, visualAdmissionReason } from '../../src/domain/visualFashion.ts';
import { outfitCoherence } from '../../src/domain/outfitCoherence.ts';
import { garmentContextReason, scoreGarmentForContext } from '../../src/domain/garmentContext.ts';
import { outfitConcepts } from '../../src/domain/outfitConcepts.ts';
import { isDateNightOccasion, stylingContext } from '../../src/domain/stylingContext.ts';
import { hasColdLayerIntent, resolveOutfitComposition, resolveStylistWeather } from '../../src/domain/outfitComposition.ts';
import { outfitStylingFeatures, recentStylingPenalty, stylingFeatureDistance } from '../../src/domain/outfitVisualSignature.ts';
import { colorTokensOf } from '../../src/domain/outfitDiversity.ts';
import { personalTaste, evaluatePersonalItem, evaluatePersonalLook } from './personal_taste.mjs';
import {
  FEEDBACK_TASTE_VERSION, evaluateFeedbackItem, evaluateFeedbackLook,
} from './feedback_taste.mjs';
import { DIRECTION_VERSION, directionDifference, selectCreativeDirectionDeck, labelCreativeDirections } from './creative_directions.mjs';
import { EDITORIAL_QUALITY_VERSION, evaluateEditorialQuality } from './editorial_quality.mjs';
import { CONCEPT_FIDELITY_VERSION, evaluateConceptFidelity, verifiedPaletteMatch } from './concept_fidelity.mjs';
import { FASHION_FINISH_VERSION, evaluateFashionFinish } from './fashion_finish.mjs';
import { isNonOutfitItem, outfitStructureReason } from '../../src/domain/outfitStructure.ts';
import { rejectForClimate, rejectForStyleOccasion, rejectForRequestIntent, isWorkoutOccasion } from '../../src/domain/occasionRules.ts';
import { editorialDeckCopy, DECK_COPY_VERSION } from './deck_editorial_copy.mjs';
import { editorialRegisterVeto, EDITORIAL_REGISTER_VERSION } from './editorial_register.mjs';
import { deliberatelyRelaxedIntent } from './editorial_intent.mjs';
import { buildPerDirectionCandidatePools } from './per_direction_retrieval.mjs';
import { refineLookSurgically, refineLooksSurgicallyInParallel } from './surgical_refiner.mjs';
import { scoreOutfitColorTheory } from '../../src/domain/colorTheory.ts';
import { scoreThermalSuitability } from '../../src/domain/outfitGrammar.ts';
import { scoreLookTasteAffinity, scoreItemTasteAffinity } from './taste_learning.mjs';
import { recordVisualCriticOutcome } from './catalog_quality_flywheel.mjs';

const slots = ['top', 'outerwear', 'bottom', 'shoes'];

/** Early staging PHOTO admission for the SAME four-real-SKU catalog contract
 * already enforced at cloud publication. Avoid wasting paid vision capacity
 * on an inherently unpublishable three-piece candidate; never fabricate one.
 */
export function eligibleCatalogFourItemPhotoCandidate(look){
  const items=look?.items;
  return Array.isArray(items)&&items.length===4&&
    slots.every(slot=>items.filter(item=>item?.macroCategory===slot).length===1)&&
    items.every(item=>item?.isShopItem===true&&typeof item.id==='string'&&item.id.length>0)&&
    new Set(items.map(item=>item.id)).size===4;
}


/** Guard against calling fashion-casual products workout equipment. A source
 * description or generic 'athletic fit' tag is not enough: the PRODUCT NAME
 * must support the intended physical activity, and hard contradictions win.
 * This is Stylist 6 retrieval admission, before price/visual ranking; it is
 * not a post-hoc change to a user's pinned SKU or a fabricated outfit.
 */
export function workoutItemTruthReason(item, context) {
  if (!isWorkoutOccasion(context?.occasion)) return null;
  const name=String(item?.name||'').toLowerCase().replace(/[-_]+/g,' ');
  const slot=String(item?.macroCategory||'');
  if (!['top','outerwear','bottom','shoes'].includes(slot)) return 'invalid_workout_slot';
  if (slot==='top') {
    if (/\b(polos?|linen|cashmere|merino|wool|flannel|oxford|poplin|dress|suit)\b/.test(name)) return 'non_workout_top';
    if (/\b(?:shirts?|button[ -]?down)\b/.test(name) && !/\b(?:t[ -]?shirts?|tee)\b/.test(name)) return 'non_workout_shirt';
    if (!/\b(?:training|workout|running|gym|sport(?:s)?wear|activewear|athletic|performance|technical|tech|quick[ -]?dry|drymove|moisture[ -]?wick)\b/.test(name)) return 'unverified_workout_top';
  }
  if (slot==='bottom') {
    if (/\b(?:jeans?|denim|chinos?|suit|tailored|wool|flannel|formal|dress|pleated|cargo)\b/.test(name)) return 'non_workout_bottom';
    if (!/\b(?:joggers?|sweatpants?|track[ -]?pants?|training|workout|running|gym|sport(?:s)?wear|activewear|athletic|technical|tech|quick[ -]?dry|drymove|shorts?)\b/.test(name)) return 'unverified_workout_bottom';
  }
  if (slot==='shoes') {
    if (/\b(?:loafer|derby|oxford|chelsea|formal|dress|suede)\b/.test(name)) return 'non_workout_footwear';
    if (!/\b(?:training|running|gym|workout|athletic|sports?|trail)\b/.test(name)) return 'unverified_workout_footwear';
  }
  if (slot==='outerwear') {
    if (/\b(?:blazer|wool|cardigan|suit|dress|denim)\b/.test(name)) return 'non_workout_layer';
    if (!/\b(?:training|running|gym|workout|activewear|athletic|performance|technical|tech|sports?|track|windbreaker)\b/.test(name)) return 'unverified_workout_layer';
  }
  return null;
}


/** Prevent a sleeveless vest from counting as the only winter coat in a
 * catalog outfit at below-5°C temperatures. This narrows only Stylist 6
 * catalog retrieval; owned garments and pinned user anchors are untouched.
 * Existing insulation/boot climate gates still validate the complete look.
 */
export function freezingCatalogVestReason(item, context) {
  if (context?.sourceMode !== 'catalog' || item?.macroCategory !== 'outerwear' ||
      !Number.isFinite(context?.weather?.temp) || context.weather.temp >= 5) return null;
  const label = `${item.name || ''} ${item.subtype || ''} ${item.fashion_subtype || ''}`.toLowerCase();
  return /\b(?:vests?|gilets?|waistcoats?)\b|жилет|безрукавк/.test(label)
    ? 'freezing_requires_sleeved_outerwear' : null;
}

const normalized = (value) => String(value || '').toLowerCase().replace(/[\s-]+/g, '_');
const known = (value) => !!value && value !== 'unknown' && value !== 'neutral';
const image = (item) => item.imageUrl || item.image_url;
const sameProduct = (a, b) => baseProductId(a.id) === baseProductId(b.id) ||
  (!!image(a) && image(a) === image(b)) ||
  (!!currentVisual(a)?.imageSha256 && currentVisual(a).imageSha256 === currentVisual(b)?.imageSha256);
const overlaps = (a, b) => a.items.filter((item) => b.items.some((other) => sameProduct(item, other))).length;
const TIE_MARGIN = 0.025;
// The hosted critic receives only one spare slot after the three intended
// directions. The fourth must be a *different viable fashion direction*,
// not just the most similarly scored clone of the lead. Keep it inside the
// same .16 deterministic quality window used for creative-direction planning.
const VISUAL_CHALLENGER_QUALITY_WINDOW = 0.16;

/** Count actual source-hash-verified, confidently IMAGE-observed permitted
 * garments in a complete outfit. A merchant name is not photographic proof:
 * blue suit pants may photograph as navy, and a catalog title may omit color.
 * Used to PRIORITIZE scarce hosted vision calls, never bypass its own verdict.
 * Unknown items remain eligible in the ordinary fallback path; locked user
 * garment choices must not be filtered by preferences.
 */
/** User-pinned garments are an explicit instruction, not an unknown
 * merchant offer that has to use up the remaining photo-color evidence
 * quota. A complete three-piece outfit with one pinned owned hero has only
 * TWO independently selected pieces to certify; requiring >=3 is impossible.
 */
export function sufficientPhotographicPaletteEvidence(evidence) {
  return !!evidence && !evidence.blocked && evidence.verified >= Math.min(3,evidence.total) &&
    evidence.verified >= evidence.total-1;
}

export function photographicPaletteEvidence(look, preferences, requiredIds = []) {
  const excluded=new Set(verifiedAvoidColors(preferences?.avoidColors));
  const preferred=new Set(verifiedAvoidColors(preferences?.favoriteColors));
  const pinned=new Set((requiredIds||[]).map(String));
  let total=0, verified=0, preferredCount=0, blocked=0;
  for(const item of look?.items||[]){
    if(pinned.has(String(item.id)))continue;
    total++;
    const observation=currentVisual(item)?.attributes?.color;
    if(!confidentVisual(observation) || typeof observation.value!=='string')continue;
    const color=String(observation.value).toLowerCase();
    const normalized=color==='gray'||color==='charcoal'?'grey':color;
    if(excluded.has(normalized))blocked++;
    else {verified++;if(preferred.has(normalized))preferredCount++;}
  }
  return {total,verified,preferred:preferredCount,blocked,
    // A certified complete outfit outranks uncertain images; a photographer's
    // verified favorite color breaks near-ties, never supersedes style.
    score:blocked?-1:(total?verified/total + .15*preferredCount/total:0)};
}

// A selected look this far below the shortlist best is decisively off the
// pace (10x the near-tie margin), not a close alternative worth showing.
const EXCLUSION_QUALITY_GAP = 0.25;
// Minimum per-currency samples before an unbudgeted premium dampener may
// apply. Below this there is no evidence for what "expensive" means here.
const PRICE_SAMPLE_MINIMUM = 8;
// Explicit thumbs-feedback retrieval seed. The saturated per-item tally from
// feedback_taste.mjs (±1) is weighted like the strongest single personal-
// taste item seed (0.70 * personal cap 0.12 ≈ 0.08): enough to reorder
// near-tie candidates when alternatives exist, never a block or a gate — a
// disliked item can still appear when the inventory genuinely cannot supply
// another eligible piece.
const FEEDBACK_ITEM_SEED_WEIGHT = 0.08;

/**
 * Per slot-and-currency typical-price bands over the admitted pool. Pure
 * evidence about this catalog — no FX, no invented budget. Exported for
 * tests.
 */
export function buildPriceProfile(catalog, serverValidatedFxRates = null) {
  // Cross-currency comparisons are enabled ONLY from the authenticated
  // cloud's already-validated CBU reference-rate snapshot. No invented FX,
  // no multiplication of USD prices against UZS without proof.
  const fx=serverValidatedFxRates && serverValidatedFxRates.UZS===1 &&
    ['USD','EUR','GBP'].every(c=>Number.isFinite(serverValidatedFxRates[c]) &&
      serverValidatedFxRates[c] > 0 && serverValidatedFxRates[c] <= 1e12)
    ? Object.freeze({...serverValidatedFxRates}) : null;
  const byBand = new Map();
  for (const item of catalog || []) {
    if (!item || !/^(top|outerwear|bottom|shoes)$/.test(item.macroCategory || '')
      || !Number.isFinite(item.price) || item.price <= 0 || !/^[A-Z]{3}$/.test(item.currency || '')) continue;
    const key = `${item.currency}|${item.macroCategory}`;
    if (!byBand.has(key)) byBand.set(key, []);
    byBand.get(key).push(item.price);
    if(fx && Number.isFinite(fx[item.currency])){
      const normalizedKey=`CBU_REFERENCE_UZS|${item.macroCategory}`;
      if(!byBand.has(normalizedKey))byBand.set(normalizedKey,[]);
      const normalizedPrice=item.price*fx[item.currency];
      if(Number.isFinite(normalizedPrice))byBand.get(normalizedKey).push(normalizedPrice);
    }
  }
  const profile = {};
  if(fx)Object.defineProperty(profile,'_verifiedFx',{value:fx,enumerable:false});
  for (const [key, prices] of byBand) {
    if (prices.length < PRICE_SAMPLE_MINIMUM) continue;
    prices.sort((a, b) => a - b);
    // A catalog dominated by luxury inventory can have a 6.5m UZS
    // 'median' trouser even when perfectly good 850k trousers are offered.
    // Keep median for provenance; use the observed lower quartile as the
    // representative accessible-price anchor for unbudgeted requests.
    profile[key] = { median: prices[Math.floor((prices.length - 1) / 2)],
      accessible: prices[Math.floor((prices.length - 1) / 4)], count: prices.length };
  }
  return profile;
}

/** No invented cap when the user did not request a budget, but a 10–20x
 * catalog-price outlier should not routinely beat an equally stylish item.
 * Compare observed same-slot prices; validated CBU reference rates enable
 * cross-currency comparisons. Without that snapshot use native currencies.
 * The 0.18 score ceiling keeps this a soft ranking signal, not a luxury ban.
 */
export const UNBUDGETED_PRICE_PENALTY_MAX = 0.18;
/** A populated currency cohort can itself be entirely luxury-biased:
 * the 2026-11-16 Render Old Money run selected a €950 Aurélien layer even
 * while affordable alternative layers existed in UZS. Compare the native
 * lower-quartile anchor with the verified CBU-normalized all-currency anchor
 * and use the better-supported accessible reference if materially lower.
 * Only a server-validated snapshot permits this comparison; the user's
 * merchant price, currency label and explicit luxury choices stay intact.
 */
export function observedPriceComparison(item, profile){
  if(!item || !profile || !Number.isFinite(item.price) || item.price<=0)return null;
  const native=profile[`${item.currency}|${item.macroCategory}`];
  const fx=profile._verifiedFx;
  const reference=fx && Number.isFinite(fx[item.currency])
    ? profile[`CBU_REFERENCE_UZS|${item.macroCategory}`] : null;
  if(reference?.count>=12){
    const amount=item.price*fx[item.currency];
    const nativeAnchor=native?.accessible > 0 ? native.accessible : native?.median;
    const referenceAnchor=reference.accessible > 0 ? reference.accessible : reference.median;
    // A 25% gap prevents minor FX/tax/merchant variation from dominating a
    // useful local cohort. If currency cohorts are sparse, the combined
    // sample remains the only observed price evidence.
    if(Number.isFinite(amount) && referenceAnchor>0 &&
        (!nativeAnchor || referenceAnchor*1.25 < nativeAnchor*fx[item.currency]))
      return {value:amount,band:reference,source:'verified_cbu_reference'};
  }
  return native ? {value:item.price,band:native,source:'same_currency'} : null;
}
export function pricePenaltyForLook(items, profile) {
  let penalty = 0, flagged = 0;
  for (const item of items || []) {
    const comparator=observedPriceComparison(item,profile);
    const anchor=comparator?.band?.accessible > 0 ? comparator.band.accessible : comparator?.band?.median;
    if (!anchor || !(comparator.value > anchor)) continue;
    const ratio = comparator.value / anchor;
    if (ratio <= 2) {
      penalty += 0.035 * (ratio - 1);
    } else {
      flagged += 1;
      // A 3x item incurs a mild penalty; a 10x luxury piece receives a
      // substantially stronger one. Never reject or fabricate a user budget.
      penalty += 0.035 + 0.05 * Math.log2(ratio / 2);
    }
  }
  return { penalty: Math.min(UNBUDGETED_PRICE_PENALTY_MAX, penalty), flagged };
}

/** Small per-item seed adjustment before the 8-piece role candidate cap.
 * Without this, a 7m trouser survives every role shortlist solely because
 * the catalog's first page is mostly luxury, so later outfit-price penalties
 * have no lower-priced alternatives to choose. Source-quoted prices only,
 * same slot/currency evidence; never an invented overall spending limit.
 */
export function unbudgetedPriceSeedAdjustment(item,profile) {
  const comparator=observedPriceComparison(item,profile);
  const anchor=comparator?.band?.accessible > 0 ? comparator.band.accessible : comparator?.band?.median;
  if(!anchor)return 0;
  const ratio=comparator.value/anchor;
  return ratio<=1 ? 0.065 : -Math.min(0.26,0.085*Math.log2(ratio));
}

/** Explicit requests for luxury/premium styling are not cost-optimized.
 * A style such as Old Money by itself is NOT a request to spend 9m UZS on
 * one sweater; price sensitivity should remain active by default.
 */
export function explicitlyRequestsLuxury(context) {
  const request = `${context?.request || ''} ${context?.brief || ''}`;
  return /\b(?:luxury|premium|designer|high[ -]?end|couture)\b|люкс|премиальн|дорог(?:ой|ие|ую)|дизайнерск/i.test(request);
}

/** Reject only unrequested extreme source-price outliers when a genuinely
 * populated slot/currency cohort proves comparable accessible stock exists.
 * This is NOT a hard user budget, exchange-rate guess, or luxury brand ban.
 * Explicit luxury instructions, favorite houses and owned/locked pieces win.
 * The default catalog should not quietly turn a 900k trouser request into
 * an 8.6m trouser simply because an editorial model likes the photograph.
 */
export function extremeUnrequestedCatalogPriceReason(item, profile, context) {
  if(context?.sourceMode !== 'catalog' || context?.budget ||
      explicitlyRequestsLuxury(context) || !Number.isFinite(item?.price) || item.price <= 0)
    return null;
  const comparator=observedPriceComparison(item,profile);
  const cohort=comparator?.band;
  if(!cohort || cohort.count<12 || !(cohort.accessible>0))return null;
  if(comparator.value < cohort.accessible*6)return null;
  const brand=String(item.brand||'').trim().toLowerCase();
  if(brand && Array.isArray(context?.preferences?.favoriteBrands) &&
      context.preferences.favoriteBrands.some(x=>String(x||'').trim().toLowerCase()===brand))return null;
  if(brand && String(context?.request||'').toLowerCase().includes(brand))return null;
  return 'extreme_unrequested_catalog_price_outlier';
}

function referenceAffinity(items, reference) {
  if (!reference) return null;
  const descriptions = items.map(describeGarment);
  const roles = descriptions.map((d, index) => {
    const expected = reference.roles[items[index].macroCategory] || [];
    return expected.some((subtype) => normalized(subtype) === normalized(d.subtype)) ? 1 : 0;
  });
  // Use the source's verified hue tokens (navy, cream, white...) instead of
  // the descriptor's coarse tone bins (cool-dark, light, mid...). Otherwise
  // paletteFit and slotColorFit were systematically 0 even for a perfect match.
  const paletteMatches = items.map(item => verifiedPaletteMatch(item,reference.palette))
    .filter(value => value !== null);
  const paletteFit = paletteMatches.length
    ? paletteMatches.filter(Boolean).length / paletteMatches.length : null;
  const slotMatches = items.flatMap(item => {
    const notes = reference.garmentNotes?.[item.macroCategory];
    const expected = colorTokensOf({ name: notes });
    if (!expected.length) return [];
    const matched = verifiedPaletteMatch(item, expected);
    return matched === null ? [] : [Number(matched)];
  });
  const layered = items.some((item) => item.macroCategory === 'outerwear');
  const layerFit = reference.layerPolicy === 'optional' || layered === (reference.layerPolicy === 'required');
  return {
    roleFit: roles.reduce((a, b) => a + b, 0) / roles.length,
    paletteFit,
    slotColorFit: slotMatches.length ? slotMatches.reduce((a, b) => a + b, 0) / slotMatches.length : null,
    layerFit,
  };
}

/**
 * Date-night register for NEW CLOTHING. "Discovery" may explore silhouettes
 * but cannot turn a smart date into resort / training wear. The shared visual
 * descriptor currently treats any "leather trainers" as minimal sneakers;
 * an explicit retro/training silhouette is still athletic/casual evidence.
 * Only scope these exclusions to smart/formal date nights. Casual occasions,
 * daywear and an explicit casual dress code retain their original freedom.
 */
export function rejectForUnsuitableDateNight(descriptor, context, item) {
  if (context.dressCode !== 'smart' && context.dressCode !== 'formal') return false;
  if (!isDateNightOccasion(context.occasion) && !isDateNightOccasion(context.request)) return false;
  const name = String(item?.name || '').toLowerCase();
  if (descriptor.slot === 'bottom') {
    // Feed taxonomy can label "Blue denim shorts" as jeans because denim
    // matches before shorts. Physical short inseams remain inappropriate
    // regardless of that imperfect subtype ordering.
    return descriptor.subtype === 'shorts' || descriptor.athletic === true ||
      /\b(shorts?|bermudas?)\b/.test(name);
  }
  if (descriptor.slot === 'top') {
    // A known resort towelling tee is daytime leisure, not an elevated date
    // base. Do not prohibit every cotton T-shirt or every linen shirt.
    return descriptor.subtype === 't-shirt' &&
      /\b(resort|towell?ing|terry|beachwear)\b/.test(name);
  }
  if (descriptor.slot === 'shoes') {
    if (descriptor.athletic || descriptor.subtype === 'sport-sneaker') return true;
    if (/\b(retro|running|training|trail|basketball|skate)\b/.test(name) &&
      /\b(sneakers?|trainers?)\b/.test(name)) return true;
    // "Leather" alone is not evidence of a minimal shoe. A deliberately
    // sleek low-top remains eligible, subject to whole-look suitability.
    if (['sneaker', 'minimal-sneaker'].includes(descriptor.subtype) &&
      !/\b(minimal|clean|plain|sleek|low[ -]?top)\b/.test(name)) return true;
  }
  return false;
}

/**
 * High-confidence catalog register: a holiday/towelling shirt or an avant-garde
 * asymmetric jacket can look individually handsome in a photo but cannot be
 * recommended as an unrequested CLASSIC OFFICE piece. This is a retrieval
 * admission rule (before ranking and NVIDIA), so a coherent replacement is
 * actually available to compete instead of wasting the critic's top-4 slots.
 * It never edits merchant metadata and does not apply to owned items, leisure
 * occasions or an explicitly requested statement garment.
 */
export function rejectUnrequestedOfficeRegisterPiece(item, context) {
  if (context?.sourceMode !== 'catalog' ||
      !['classic','old_money','semi_classic','business_casual'].includes(context?.style) ||
      !/\b(work|office|business|meeting|conference)\b/i.test(String(context?.occasion || ''))) return null;
  const name = String(item?.name || '');
  const request = String(context?.request || '');
  if (item?.macroCategory === 'top') {
    const explicitResortTop =
      /\b(?:resort|beach|aloha|hawaiian|holiday)\b.{0,35}\b(?:shirt|tee|polo|top)\b/i.test(name) ||
      /\b(?:terry(?:[ -]?towell(?:ing)?)?|towell?ing|towel[ -]?cloth|beachwear)\b.{0,35}\b(?:shirt|tee|polo|top)\b/i.test(name);
    if (explicitResortTop && !/\b(?:resort|beach|aloha|hawaiian|terry|towell?ing|towel[ -]?cloth)\b/i.test(request))
      return 'unrequested_resort_top_in_polished_office';
  }
  if (item?.macroCategory === 'outerwear' && context.style === 'classic') {
    // Verified source image: "Icon guru-collar wool-blend jacket with
    // off-centre fastening" reads avant-garde, not traditional office.
    const statement = /\b(?:guru[ -]?collar|off[ -]?cent(?:er|re)|asymmetri(?:c|cal))\b/i.test(name);
    if (statement && !/\b(?:guru[ -]?collar|asymmetri(?:c|cal)|off[ -]?cent(?:er|re)|statement[ -]?jacket)\b/i.test(request))
      return 'unrequested_statement_jacket_in_classic_office';
  }
  return null;
}

/**
 * Catalog-only quiet-smart layer guard. A known leisure/technical sport shell
 * has a different visual register from classic office and old-money evening
 * tailoring. The name must explicitly identify the leisure/training purpose:
 * technical fabric alone is not evidence of an unsuitable garment.
 *
 * This is not a global jacket ban: casual/travel, user-directed sportswear,
 * wardrobe items, and normal minimalist layering are unaffected.
 */
export function rejectQuietSmartLeisureLayer(descriptor, context, item) {
  const dressedQuiet = ['classic','old_money','semi_classic'].includes(context.style) &&
    ['smart','formal'].includes(context.dressCode) &&
    /\b(work|office|business|date|dinner|evening)\b/i.test(
      `${context.occasion || ''} ${context.request || ''}`);
  // Actual owner iOS QA, v51: Old Money / Casual still admitted the
  // Navy Technical Leisure Blazer. Casual is a dress-code level, NOT a
  // request for sportswear. A known leisure shell contradicts a quiet
  // heritage capsule even on weekends, unless explicitly asked for.
  const oldMoneyWeekend = context.style === 'old_money' &&
    /\b(casual|weekend|brunch|outing)\b|повседнев|выходн|прогулк/i.test(
      `${context.occasion || ''} ${context.request || ''}`);
  if (context.sourceMode !== 'catalog' ||
      descriptor.slot !== 'outerwear' || !(dressedQuiet || oldMoneyWeekend)) return false;
  // A user explicitly choosing sporty outerwear outranks stylist aesthetics,
  // without waiving the existing physical safety or budget gates.
  if (/\b(technical leisure|sporty jacket|track jacket|training jacket|reversible resort jacket|denim leisure blazer)\b/i
    .test(context.request || '')) return false;
  const name = String(item?.name || '');
  return /\b(technical[ -]?leisure|track jacket|training jacket|running jacket|sport[s]? jacket)\b/i.test(name) ||
    // Live staging v52: Aurélien's literal "Dark Blue Denim Leisure Blazer"
    // looked like an elevated second layer to the generic descriptor, even
    // though the merchant explicitly identifies denim leisure, not tailoring.
    (oldMoneyWeekend && /\bdenim\s+leisure\s+(?:blazer|jacket)\b/i.test(name)) ||
    // Owner iOS screenshot: a bright zip-front REVER-SIBLE RESORT shell
    // replaced tailoring in a semi-classic romantic-date outfit. Both
    // words must be explicit SKU evidence: an ordinary resort blazer,
    // reversible *tailored* jacket or plain cotton jacket is NOT banned.
    /\breversible\s+resort\s+(?:jacket|blouson)\b/i.test(name);
}

/**
 * Quiet-style fit is a product-level gate for a smart outfit, not a blanket
 * ban on denim or comfort shoes. These are identifiable mismatches from
 * actual catalog metadata/validated descriptors, before shortlist ranking:
 *
 *  - Old Money date night should not default to jeans, unless requested.
 *  - Classic/Semi-Classic/Old Money smart work and Old Money smart dates
 *    should not default to a visibly athletic, chunky or rugged sole.
 *
 * Casual, travel, athletic, user-requested items, and all owned wardrobe
 * modes are outside this catalog-only editorial rule.
 */
export function rejectPolishedContextMismatch(descriptor, context, item) {
  if (context.sourceMode !== 'catalog' || context.dressCode !== 'smart') return false;
  const quiet = ['classic', 'semi_classic', 'old_money'].includes(context.style);
  if (!quiet) return false;
  const dateNight = isDateNightOccasion(context.occasion);
  const work = /\b(work|office|business)\b/i.test(String(context.occasion || ''));
  const userBrief = String(context.request || '');
  if (context.style === 'old_money' && dateNight && descriptor.slot === 'bottom' &&
      descriptor.subtype === 'jeans' && !/\b(jeans?|denim)\b/i.test(userBrief)) return true;
  if (descriptor.slot !== 'shoes' || (!work && !dateNight)) return false;
  if (/\b(chunky|lug[ -]?sole|rugged|sport[ -]?sole|comfort[ -]?sole)\b/i.test(userBrief))
    return false;
  // No rejection on unknown soles: never infer actual shoe construction
  // from leather, price, brand or store alone.
  return descriptor.casualSole === true;
}

/** A smart date outfit needs polish even when every individual SKU is valid. */
export function rejectUnpolishedDateNightLook(items, context) {
  if (context.dressCode !== 'smart' && context.dressCode !== 'formal') return false;
  if (!isDateNightOccasion(context.occasion) && !isDateNightOccasion(context.request)) return false;
  const top = items.find(item => item.macroCategory === 'top');
  const shoe = items.find(item => item.macroCategory === 'shoes');
  const hasLayer = items.some(item => item.macroCategory === 'outerwear');
  if (!top || !shoe || hasLayer) return false;
  const base = describeGarment(top), footwear = describeGarment(shoe);
  return base.subtype === 't-shirt' &&
    ['sneaker','minimal-sneaker','sport-sneaker'].includes(footwear.subtype);
}

/**
 * Footwear-register tie-back for elevated occasions (bounded, never a gate).
 *
 * Deck reviews repeatedly show trainer-only footwear losing the shoe-register
 * read at quiet styles worn to dressed occasions, even though equally
 * coherent dress shoes exist in the same catalog. The elevated register is a
 * property of the PAIR: a quiet/elevated style (constant table below) at an
 * occasion whose register expects shoes (constant table below — the
 * smart-work set the shared context already recognises, plus the conference /
 * gallery / dinner evening occasions from the reviews). Casual styles,
 * travel, weekends and athletic contexts are deliberately untouched, and
 * warm-weather layering behavior is out of scope here.
 *
 * The penalty is a tiny bounded score adjustment (FOOTWEAR_REGISTER_PENALTY,
 * about half the 0.025 near-tie margin): it reorders near-ties toward dress
 * shoes, never rejects, and is skipped entirely unless the retrieval's
 * admitted shoe pool demonstrably contains a non-trainer option that passed
 * every hard gate for this context — when the only feasible shoes are
 * trainers, nothing fires. A sleek minimal/low-top sneaker keeps the quiet
 * register, mirroring the documented smart date-night boundary.
 */
export const FOOTWEAR_REGISTER_PENALTY = 0.024;
const ELEVATED_REGISTER_STYLES = ['old_money', 'classic', 'semi_classic', 'business_casual', 'smart_casual'];
const ELEVATED_REGISTER_OCCASIONS =
  /\b(conference|gallery|exhibition|museum|dinner|date(?:[\s_-]?night)?|cocktail|opera|theat(?:er|re)|wedding|business|meeting|work|office)\b/i;
const SLEEK_SNEAKER = /\b(minimal|clean|plain|sleek|low[ -]?top)\b/i;

export function elevatedFootwearRegisterContext(context) {
  return ELEVATED_REGISTER_STYLES.includes(context?.style) &&
    ELEVATED_REGISTER_OCCASIONS.test(String(context?.occasion || ''));
}

export function trainerFootwearDescriptor(descriptor, item) {
  if (descriptor?.slot !== 'shoes') return false;
  if (descriptor.athletic === true ||
      ['sport-sneaker', 'sneaker'].includes(descriptor.subtype)) return true;
  // The shared descriptor classifies any "leather trainers" listing as a
  // minimal sneaker; without minimal/clean/low-top evidence that listing is
  // still a generic trainer (same boundary as the smart date-night gate).
  return descriptor.subtype === 'minimal-sneaker' &&
    !SLEEK_SNEAKER.test(String(item?.name || ''));
}

export function footwearRegisterPenaltyForLook(items, descriptors, context, nonTrainerShoeFeasible) {
  if (nonTrainerShoeFeasible !== true || !elevatedFootwearRegisterContext(context)) return 0;
  const shoes = (descriptors || []).flatMap((descriptor, index) =>
    descriptor?.slot === 'shoes' && items?.[index]?.macroCategory === 'shoes'
      ? [[descriptor, items[index]]] : []);
  return shoes.length > 0 &&
    shoes.every(([descriptor, item]) => trainerFootwearDescriptor(descriptor, item))
    ? FOOTWEAR_REGISTER_PENALTY : 0;
}

/**
 * Bounded polish tie-break for elevated catalog contexts: henleys in classic/old-money
 * business tailoring and sleeveless tank tops as a primary top on elevated occasions
 * yield to collared shirts, fine knits, or knit polos unless user-requested.
 */
export const ELEVATED_BASE_POLISH_PENALTY = 0.045;
export function elevatedBasePolishPenaltyForLook(items, descriptors, context) {
  if (context?.sourceMode !== 'catalog' || !context?.style || !context?.occasion) return 0;
  const occasion = String(context.occasion || '');
  const elevatedOccasion = ELEVATED_REGISTER_OCCASIONS.test(occasion);
  if (!elevatedOccasion) return 0;
  const elevatedStyle = ELEVATED_REGISTER_STYLES.includes(context.style) || context.style === 'minimalist';
  if (!elevatedStyle) return 0;
  const userReq = String(context?.request || '');
  const tops = (items || []).filter((item) => item?.macroCategory === 'top');
  for (const top of tops) {
    const name = String(top?.name || '');
    if (/\btank[\s-]*top\b/i.test(name) && !/\btank\b/i.test(userReq)) {
      return ELEVATED_BASE_POLISH_PENALTY;
    }
    const formalStyle = ['old_money', 'classic', 'business_casual', 'semi_classic'].includes(context.style);
    if (formalStyle && /\bhenley\b/i.test(name) && !/\bhenley\b/i.test(userReq) &&
        /\b(work|office|business|meeting|conference|wedding|dinner|gallery)\b/i.test(occasion)) {
      return ELEVATED_BASE_POLISH_PENALTY;
    }
  }
  const hasEspadrille = (descriptors || []).some((d, idx) =>
    d?.slot === 'shoes' && items?.[idx]?.macroCategory === 'shoes' &&
    (d.subtype === 'espadrille' || d.subtype === 'boat-shoe'));
  if (hasEspadrille && !/\b(espadrilles?|boat)\b/i.test(userReq) &&
      /\b(work|office|business|meeting|conference|dinner|date(?:[\s_-]?night)?|cocktail|opera|theat(?:er|re)|wedding|gallery)\b/i.test(occasion)) {
    return ELEVATED_BASE_POLISH_PENALTY;
  }
  return 0;
}

/**
 * Single-currency preference for one look: all-shown-currency decks total
 * honestly and shop simply. Tie-break scale only — never overrides fit.
 * Exported for tests.
 */
export function singleCurrencyBonus(items) {
  const currencies = new Set(
    (items || []).map((item) => item?.currency).filter(Boolean).map(String));
  return currencies.size === 1 ? 0.02 : 0;
}

/**
 * Merchant-offer price freshness honesty (gate F). A stale or untimestamped
 * merchant offer must not outrank an equally coherent candidate whose price
 * was verifiably seen recently, but staleness is evidence about the OFFER,
 * never about the garment: the penalty is bounded at 0.035 total — about one
 * tie margin beyond the 0.025 near-tie threshold and ~5% of the 0.68
 * coherence weight — so it reorders near-ties toward verifiable recency and
 * can never rescue an incoherent look or override any hard gate.
 *
 * Per selected item: stale 0.0125, unknown 0.007, fresh/recent 0, summed
 * then capped at PRICE_FRESHNESS_PENALTY_MAX. Only shoppable pieces pay:
 * owned wardrobe items carry no merchant offer and no staleness claim.
 * Items that predate the freshness contract (no `priceFreshness` field) pay
 * nothing — the penalty is never invented from missing data the producer
 * never claimed. Exported for tests.
 */
export const PRICE_FRESHNESS_PENALTY_MAX = 0.035;
const PRICE_FRESHNESS_TIER_PENALTY = { fresh: 0, recent: 0, stale: 0.0125, unknown: 0.007 };

export function priceFreshnessPenaltyForLook(items) {
  let penalty = 0;
  for (const item of items || []) {
    if (item?.isShopItem !== true) continue;
    penalty += PRICE_FRESHNESS_TIER_PENALTY[item?.priceFreshness] || 0;
  }
  return Math.min(PRICE_FRESHNESS_PENALTY_MAX, penalty);
}

/**
 * Exclusion quality floor: when previously displayed products were excluded
 * and a selected look scores decisively below the shortlist best, prefer a
 * smaller honest deck over a substantially worse outfit. Never empties the
 * deck — the top selected look is kept and the limit is disclosed.
 * Exported for tests.
 */
export function applyExclusionQualityFloor(selected, best, exclusionsApplied) {
  if (!exclusionsApplied || !Number.isFinite(best) || !selected.length) return { kept: selected, limited: false };
  const kept = selected.filter((look) => (look.fashion?.score ?? -Infinity) >= best - EXCLUSION_QUALITY_GAP);
  if (kept.length === selected.length) return { kept: selected, limited: false };
  if (!kept.length) {
    const top = selected.reduce((a, b) => (b.fashion?.score ?? -Infinity) > (a.fashion?.score ?? -Infinity) ? b : a);
    return { kept: [top], limited: true };
  }
  return { kept, limited: true };
}

export const FASHION_QUALITY_VERSION = 's6-fashion-quality-v1';

const OFFICE_INTENT = /\b(work|office|business|meeting|conference)\b|работ|офис|делов|встреч|\b(ofis|ish|biznes|uchrashuv)\b/i;

const QUIET_OFFICE_STYLES = new Set(['classic','old_money','semi_classic','business_casual']);
const QUIET_LIFESTYLE_STYLES = new Set(['classic','old_money','semi_classic']);
const CASUAL_INTENT = /\b(casual|weekend|date|dinner|brunch|outing|evening|weekend)\b|повседнев|выходн|ужин|прогулк|свидан/i;
function fashionQualityApplies(context) {
  const style = String(context?.style || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  const occasion = String(context?.occasion || '');
  const req = String(context?.request || '');
  const brief = String(context?.brief || '');
  const office = OFFICE_INTENT.test(occasion) || OFFICE_INTENT.test(req) || OFFICE_INTENT.test(brief);
  const quietLifestyle = QUIET_LIFESTYLE_STYLES.has(style) &&
    CASUAL_INTENT.test(`${occasion} ${req} ${brief}`);
  return context?.sourceMode === 'catalog' && QUIET_OFFICE_STYLES.has(style) &&
    (office || quietLifestyle) &&
    !(Array.isArray(context?.requiredIds) && context.requiredIds.length);
}
const inactiveFashionQuality = () => ({ version:FASHION_QUALITY_VERSION,active:false,
  paletteHarmony:null,shoeAppropriateness:null,silhouetteBalance:null,
  textureCoordination:null,boringOfficePenalty:0,score:null,adjustment:0 });

const QUIET_PALETTE = new Set([
  'navy', 'blue', 'grey', 'gray', 'charcoal', 'black', 'white',
  'cream', 'beige', 'tan', 'brown', 'camel', 'olive', 'khaki',
  'burgundy', 'forest_green', 'taupe', 'ecru', 'stone', 'sand',
  'light', 'mid', 'cool-dark', 'warm-dark', 'dark',
  'light-blue', 'dark-neutral', 'indigo',
]);

function itemColorToken(item) {
  const explicit = typeof item?.color === 'string' ? colorTokensOf({ color:item.color }) : [];
  if (explicit.length === 1) return explicit[0];
  if (explicit.length > 1) return null;
  const fromName = colorTokensOf({ name:item?.name || item?.title || '' });
  // A coarse "earth", "dark" or "light" bin is not an exact color observation.
  return fromName.length === 1 ? fromName[0] : null;
}

function computePaletteHarmony(items, descriptors, context, coherencePalette) {
  const colors = items.map((item, i) => itemColorToken(item, descriptors[i])).filter(Boolean);
  const base = Number.isFinite(coherencePalette) ? coherencePalette : 0.75;
  const style = String(context?.style || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  const occasion = String(context?.occasion || '').toLowerCase();
  const req = String(context?.request || '').toLowerCase();
  const brief = String(context?.brief || '').toLowerCase();
  const quiet = ['classic', 'old_money', 'semi_classic', 'business_casual', 'smart_casual'].includes(style) ||
    OFFICE_INTENT.test(occasion) || OFFICE_INTENT.test(req) || OFFICE_INTENT.test(brief);

  let bonus = 0;
  if (quiet && colors.length > 0) {
    const quietMatchCount = colors.filter(c => QUIET_PALETTE.has(c)).length;
    if (quietMatchCount === colors.length) {
      bonus += 0.12;
    } else if (quietMatchCount / colors.length >= 0.75) {
      bonus += 0.06;
    }
  }

  const clashing = items.some(item => {
    const text = `${item.name || item.title || ''} ${item.color || ''}`.toLowerCase();
    return /\b(neon|fluorescent|electric[ -]blue|hot[ -]pink|bright[ -]yellow)\b/.test(text);
  });
  if (clashing && quiet) {
    bonus -= 0.25;
  }

  const uniqueHues = new Set(colors);
  if (uniqueHues.size > 3 && quiet) {
    bonus -= 0.08;
  }

  return Math.max(0, Math.min(1, base + bonus));
}

function itemSubtype(item, descriptor) {
  if (descriptor?.subtype && descriptor.subtype !== 'unknown' && descriptor.subtype !== 'none') {
    return descriptor.subtype.toLowerCase().replace(/_/g, '-');
  }
  const explicit = item?.subtype || item?.fashion_subtype ||
    (typeof item?.type === 'string' && item.type !== item?.macroCategory ? item.type : '');
  if (explicit) return String(explicit).toLowerCase().replace(/_/g, '-');
  if (item) {
    const desc = describeGarment(item);
    if (desc?.subtype && desc.subtype !== 'unknown' && desc.subtype !== 'none') {
      return desc.subtype.toLowerCase().replace(/_/g, '-');
    }
  }
  return '';
}

function computeShoeAppropriateness(items, descriptors, context) {
  const shoeDesc = descriptors.find(d => d.slot === 'shoes');
  const shoeItem = items.find(i => i.macroCategory === 'shoes');
  if (!shoeDesc && !shoeItem) return 0.5;

  const style = String(context?.style || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  const occasion = String(context?.occasion || '').toLowerCase();
  const req = String(context?.request || '').toLowerCase();
  const brief = String(context?.brief || '').toLowerCase();
  const isWork = OFFICE_INTENT.test(occasion) || OFFICE_INTENT.test(req) || OFFICE_INTENT.test(brief);
  const isQuietLifestyle = ['classic', 'old_money', 'semi_classic'].includes(style) &&
    !isWork && CASUAL_INTENT.test(`${occasion} ${req} ${brief}`);
  const isQuietOrWork = ['classic', 'old_money', 'semi_classic', 'business_casual'].includes(style) ||
    isWork ||
    /\b(work|office|business|meeting|conference|formal)\b/i.test(`${occasion} ${req} ${brief}`);

  const sub = itemSubtype(shoeItem, shoeDesc);
  const text = `${shoeItem?.name || shoeItem?.title || ''} ${shoeItem?.type || ''}`.toLowerCase();

  if (isQuietOrWork) {
    // Explicit shoe preferences outrank this purely editorial prior.
    if (/\b(sneakers?|trainers?)\b|кроссовк|кед/i.test(`${req} ${brief}`) &&
        /^(sport-sneaker|sneaker|minimal-sneaker)s?$/i.test(sub)) return 0.90;
    if (/^(?:.*[_-])?(loafer|oxford|monk(?:[_-]?strap)?|brogue|dress[_-]?shoe|chelsea(?:[_-]?boot)?|dress[_-]?boot)s?$|^(?:.*[_-])?derb(?:y|ies|ys)$/i.test(sub) ||
        /\b(loafers?|derb(?:y|ies|ys)|oxfords?|monk[ -]?straps?|chelsea(?:[ -]?boots?)?|brogues?|dress[ -]shoes?|dress[ -]boots?)\b|дерби|оксфорд|туфл|броги|монк|\btufli\b/i.test(text)) {
      if (shoeDesc?.soleProfile === 'dress' || /\b(leather|blake|welt|calfskin)\b|кож[а-я]*|замш[а-я]*|\b(charm|teri)\b/i.test(text)) {
        return 1.0;
      }
      return 0.95;
    }
    if (sub === 'minimal-sneaker' || SLEEK_SNEAKER.test(text)) {
      // Old Money weekend can genuinely use a clean low-profile sneaker.
      // Running, retro/chunky and trail shoes remain less appropriate.
      return isQuietLifestyle ? (shoeDesc?.casualSole ? 0.77 : 0.84)
        : shoeDesc?.casualSole ? 0.60 : 0.68;
    }
    if (/^(sport-sneaker|sneaker|hiking-boot)s?$/i.test(sub) ||
        shoeDesc?.athletic || shoeDesc?.casualSole ||
        /\b(running|training|athletic|trail|sports?|retro|chunky)\b|кроссовк|кед|бегов/i.test(text)) {
      return 0.20;
    }
    if (/^(espadrille|boat-shoe|sandal|driver)s?$/i.test(sub) ||
        /\b(espadrilles?|boat[ -]shoes?|sandals?|drivers?|slides?)\b|сандал|шлеп/i.test(text)) {
      return 0.35;
    }
    return 0.60;
  }

  if (/^(sport-sneaker|sneaker|minimal-sneaker)s?$/i.test(sub)) {
    return 0.95;
  }
  return 0.80;
}

function computeSilhouetteBalance(items, descriptors, context, coherenceProportion) {
  const base = Number.isFinite(coherenceProportion) ? coherenceProportion : 0.80;
  const topDesc = descriptors.find(d => d.slot === 'top');
  const botDesc = descriptors.find(d => d.slot === 'bottom');
  const outerDesc = descriptors.find(d => d.slot === 'outerwear');
  const botItem = items.find(i => i.macroCategory === 'bottom');
  const outerItem = items.find(i => i.macroCategory === 'outerwear');

  let bonus = 0;
  if (topDesc && botDesc) {
    const topVol = topDesc.volume;
    const botVol = botDesc.volume;
    if (topVol && botVol && topVol !== 'unknown' && botVol !== 'unknown') {
      if (topVol === botVol) bonus += 0.05;
      else if ((topVol === 'slim' && botVol === 'regular') ||
               (topVol === 'regular' && botVol === 'wide')) bonus += 0.05;
      else if (topVol === 'wide' && botVol === 'slim') bonus -= 0.05;
    }
  }

  const botSub = itemSubtype(botItem, botDesc);
  const outerSub = itemSubtype(outerItem, outerDesc);

  if (botSub && /^(tailored[_-]?(?:trouser|pants?)|trouser|pants?|slacks?)s?$/i.test(botSub)) {
    bonus += 0.05;
  }
  if (outerSub && /^(blazer|cardigan|coat)s?$/i.test(outerSub)) {
    bonus += 0.05;
  }

  return Math.max(0, Math.min(1, base + bonus));
}

function computeTextureCoordination(items, descriptors, context, coherenceTexture) {
  const base = Number.isFinite(coherenceTexture) ? coherenceTexture : 0.78;
  let bonus = 0;
  const hasKnit = descriptors.some((d, idx) => {
    const itSub = itemSubtype(items[idx], d);
    const itTex = (items[idx]?.texture || '').toLowerCase();
    const itText = `${items[idx]?.name || items[idx]?.title || ''} ${items[idx]?.type || ''}`.toLowerCase();
    return /^(fine-knit|sweater|cardigan|knit-trouser)s?$/i.test(d.subtype) ||
      /^(fine-knit|sweater|cardigan|knit-trouser)s?$/i.test(itSub) ||
      /^(knit|fine-knit)$/i.test(d.texture) ||
      /^(knit|fine-knit)$/i.test(itTex) ||
      /\b(merino|cashmere|wool|knit|ribbed)\b/i.test(`${d.evidence?.join(' ') || ''}`) ||
      /\b(merino|cashmere|wool|knit|ribbed)\b|шерст|кашемир|меринос|трикотаж|вязаный/i.test(itText);
  });
  const hasTailored = descriptors.some((d, idx) => {
    const itSub = itemSubtype(items[idx], d);
    const itTex = (items[idx]?.texture || '').toLowerCase();
    const itText = `${items[idx]?.name || items[idx]?.title || ''} ${items[idx]?.type || ''}`.toLowerCase();
    return /^(blazer|tailored[_-]?(?:trouser|pants?)|suit[_-]pants?)s?$/i.test(d.subtype) ||
      /^(blazer|tailored[_-]?(?:trouser|pants?)|suit[_-]pants?)s?$/i.test(itSub) ||
      /^(flannel|wool|tweed|suiting)$/i.test(d.texture) ||
      /^(flannel|wool|tweed|suiting)$/i.test(itTex) ||
      /\b(flannel|wool|tweed|suiting)\b|фланел|шерст|твид|костюмн/i.test(itText);
  });
  const hasLeather = descriptors.some((d, idx) => {
    const itSub = itemSubtype(items[idx], d);
    const itTex = (items[idx]?.texture || '').toLowerCase();
    const itText = `${items[idx]?.name || items[idx]?.title || ''} ${items[idx]?.type || ''}`.toLowerCase();
    return (d.slot === 'shoes' || items[idx]?.macroCategory === 'shoes') && (
      /^(?:.*[_-])?(loafer|oxford|monk(?:[_-]?strap)?|brogue|dress[_-]?shoe|chelsea(?:[_-]?boot)?|dress[_-]?boot)s?$|^(?:.*[_-])?derb(?:y|ies|ys)$/i.test(d.subtype) ||
      /^(?:.*[_-])?(loafer|oxford|monk(?:[_-]?strap)?|brogue|dress[_-]?shoe|chelsea(?:[_-]?boot)?|dress[_-]?boot)s?$|^(?:.*[_-])?derb(?:y|ies|ys)$/i.test(itSub) ||
      /^(leather|suede)$/i.test(d.texture) ||
      /^(leather|suede)$/i.test(itTex) ||
      /\b(leather|suede|calfskin)\b|кож[а-я]*|замш[а-я]*|\b(charm|teri)\b/i.test(itText)
    );
  });

  if (hasKnit && hasTailored) bonus += 0.10;
  if (hasTailored && hasLeather) bonus += 0.05;

  return Math.max(0, Math.min(1, base + bonus));
}

function computeBoringOfficePenalty(items, descriptors, context) {
  const topDesc = descriptors.find(d => d.slot === 'top');
  const botDesc = descriptors.find(d => d.slot === 'bottom');
  const outerDesc = descriptors.find(d => d.slot === 'outerwear');
  const topItem = items.find(i => i.macroCategory === 'top');
  const botItem = items.find(i => i.macroCategory === 'bottom');
  const outerItem = items.find(i => i.macroCategory === 'outerwear');

  const outerSub = itemSubtype(outerItem, outerDesc);

  const hasOuter = Boolean(outerItem && outerSub !== 'none') ||
    Boolean(outerSub && outerSub !== 'unknown' && outerSub !== 'none');
  if (hasOuter) {
    return 0;
  }

  const style = String(context?.style || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  const occasion = String(context?.occasion || '').toLowerCase();
  const req = String(context?.request || '').toLowerCase();
  const brief = String(context?.brief || '').toLowerCase();
  const isWork = OFFICE_INTENT.test(occasion) || OFFICE_INTENT.test(req) || OFFICE_INTENT.test(brief) ||
    /\b(work|office|business|meeting)\b/i.test(`${occasion} ${req} ${brief}`);

  if (!isWork) return 0; // weekend simplicity is not an office-quality defect

  const temp = Number(context?.weather?.temp ?? context?.weather?.temperature);
  const intentionallySimple = /\b(no jacket|no blazer|no layer|without (?:a )?jacket|just a shirt)\b|без пиджак|без куртк|без слоя/i.test(`${req} ${brief}`);
  if ((Number.isFinite(temp) && temp >= 25) || intentionallySimple) return 0;
  const topSub = itemSubtype(topItem, topDesc);
  const botSub = itemSubtype(botItem, botDesc);
  const isShirt = /^(shirt|dress[_-]?shirt|button[_-]?down|oxford([_-]?shirt)?)s?$/i.test(topSub);
  const isTrouser = /^(trouser|tailored[_-]?(?:trouser|pants?)|suit[_-]pants?|chino|pants?|slacks?)s?$/i.test(botSub);

  if (isShirt && isTrouser) {
    const interestingTexture = descriptors.some((d, idx) => {
      const itTex = (items[idx]?.texture || '').toLowerCase();
      const itPat = (items[idx]?.pattern || '').toLowerCase();
      const itText = `${items[idx]?.name || items[idx]?.title || ''} ${items[idx]?.type || ''}`.toLowerCase();
      return /^(fine-knit|knit|flannel|tweed|corduroy|linen)$/i.test(d.texture) ||
        /^(fine-knit|knit|flannel|tweed|corduroy|linen)$/i.test(itTex) ||
        ['stripe', 'check'].includes(d.pattern) ||
        ['stripe', 'check'].includes(itPat) ||
        /\b(flannel|tweed|corduroy|linen|stripe|check|plaid)\b|фланел|твид|вельвет|лен|льн|полоск|клетк/i.test(itText);
    });
    if (!interestingTexture) {
      return 0.10;
    }
    return 0.05;
  }
  return 0;
}

/**
 * Fashion-quality evaluator: bounded whole-look styling assessment
 * incorporating palette harmony, shoe appropriateness, silhouette balance,
 * texture coordination, and boring office penalty.
 */
export function evaluateFashionQuality(lookOrItems, context = {}) {
  if (!fashionQualityApplies(context)) return inactiveFashionQuality();
  const rawItems = Array.isArray(lookOrItems) ? lookOrItems : (lookOrItems?.items || []);
  const items = Array.isArray(rawItems) ? rawItems.filter(Boolean) : [];
  const look = (lookOrItems && !Array.isArray(lookOrItems)) ? lookOrItems : { items };
  const descriptors = items.map(describeGarment);

  const coherencePalette = look?.fashion?.dimensions?.palette;
  const coherenceProportion = look?.fashion?.dimensions?.proportion;
  const coherenceTexture = look?.fashion?.dimensions?.texture;

  const paletteHarmony = computePaletteHarmony(items, descriptors, context, coherencePalette);
  const shoeAppropriateness = computeShoeAppropriateness(items, descriptors, context);
  const silhouetteBalance = computeSilhouetteBalance(items, descriptors, context, coherenceProportion);
  const textureCoordination = computeTextureCoordination(items, descriptors, context, coherenceTexture);
  const boringOfficePenalty = computeBoringOfficePenalty(items, descriptors, context);

  const score = Math.max(0, Math.min(1,
    0.25 * paletteHarmony +
    0.30 * shoeAppropriateness +
    0.20 * silhouetteBalance +
    0.25 * textureCoordination -
    boringOfficePenalty
  ));

  const adjustment = Math.max(-0.08, Math.min(0.06, (score - 0.75) * 0.25));

  return {
    paletteHarmony: Number(paletteHarmony.toFixed(4)),
    shoeAppropriateness: Number(shoeAppropriateness.toFixed(4)),
    silhouetteBalance: Number(silhouetteBalance.toFixed(4)),
    textureCoordination: Number(textureCoordination.toFixed(4)),
    boringOfficePenalty: Number(boringOfficePenalty.toFixed(4)),
    score: Number(score.toFixed(4)),
    adjustment: Number(adjustment.toFixed(4)),
    active: true,
    version: FASHION_QUALITY_VERSION,
  };
}

/**
 * Bounded fashion-quality reranker for final look selection.
 * Reranks candidate looks by evaluating fashion quality signals and applying
 * bounded quality adjustments.
 */
export function rerankFashionCandidates(candidates, context = {}) {
  if (!Array.isArray(candidates)) return [];
  if (!fashionQualityApplies(context)) return candidates;
  for (const look of candidates) {
    if (!look) continue;
    if (!look.fashionQuality) {
      look.fashionQuality = look.fashion?.fashionQuality || evaluateFashionQuality(look, context);
    }
    const quality = look.fashionQuality;
    if (look.fashion) {
      look.fashion.fashionQuality = quality;
      if (Number.isFinite(look.fashion.score) && !look.fashion.qualityAdjustmentApplied && Number.isFinite(quality?.adjustment)) {
        look.fashion.score = Number((look.fashion.score + quality.adjustment).toFixed(4));
        look.fashion.qualityAdjustmentApplied = true;
      }
    } else if (Number.isFinite(look.seedScore) && !look.qualityAdjustmentApplied && Number.isFinite(quality?.adjustment)) {
      look.seedScore = Number((look.seedScore + quality.adjustment).toFixed(4));
      look.qualityAdjustmentApplied = true;
    }
  }
  return candidates.sort((a, b) => {
    const sa = Number.isFinite(a?.fashion?.score) ? a.fashion.score : (Number.isFinite(a?.seedScore) ? a.seedScore : -Infinity);
    const sb = Number.isFinite(b?.fashion?.score) ? b.fashion.score : (Number.isFinite(b?.seedScore) ? b.seedScore : -Infinity);
    if (sb !== sa) return sb - sa;
    return String(a?.id || '').localeCompare(String(b?.id || ''));
  });
}

/** A generic Old Money / Casual chip is not a summer-holiday brief.
 * The owner iOS QA surfaced terry resort shirts and two SHORTS looks at
 * unknown weather (November). Prefer versatile tailoring/knits until there
 * is explicit warm-weather evidence. Do not override summer or a deliberate
 * shorts request, and do not affect owned/anchored garments.
 */
export function rejectUnrequestedRivieraPiece(descriptor, context, item) {
  if(context?.sourceMode !== 'catalog' || context?.style !== 'old_money' ||
    !/\b(casual|weekend|outing|brunch)\b|повседнев|выходн|прогулк/i.test(
      `${context?.occasion || ''} ${context?.request || ''}`)) return null;
  const brief=String(context.request || '');
  const explicitSummer=/\b(summer|beach|resort|coastal|riviera|holiday|vacation|shorts?|bermudas?)\b|летн|пляж|курорт|шорт/i.test(brief);
  const warmWeather=Number.isFinite(context?.weather?.temp) && context.weather.temp>=24;
  if(explicitSummer || warmWeather) return null;
  const name=String(item?.name || '');
  if(descriptor.slot==='bottom' && (descriptor.subtype==='shorts' ||
    // The 2026-11-16 owner Render iOS test surfaced Zara's literal
    // "Pleated Relaxed Fit Culotte Trousers" as calf-exposing shorts,
    // even though its inferred subtype was 'tailored-trouser'.
    /\b(shorts?|bermudas?|culottes?)\b/i.test(name)))
    return 'unknown_weather_unrequested_short_bottom';
  if(descriptor.slot==='top' &&
    /\b(terry|towell?ing|beachwear|resort(?:[ -]wear)?)\b/i.test(name) &&
    /\b(shirts?|tees?|t-shirts?|polos?|tops?)\b/i.test(name))
    return 'unknown_weather_resort_terry_top';
  return null;
}

/** An Old Money concept is not permission to show a generic sports hoodie.
 * User-requested hoodies, locked garments and owned wardrobe remain intact.
 */
export function quietLuxuryHoodieReason(item, descriptor, context) {
  const style = String(context?.style || '').toLowerCase().replace(/[\s-]+/g,'_');
  if(context?.sourceMode !== 'catalog' || style !== 'old_money' ||
      item?.macroCategory !== 'outerwear') return null;
  const requested = String(context?.request || '');
  // Explicit user intent wins. A hooded item owned by the user is already
  // handled by the source-mode check above; never silently replace it.
  if(/\bhood(?:ie|ies|y|ed)\b|\bscuba\b|худи|капюшон/i.test(requested)) return null;
  const title = String(item?.name || '');
  // Live Render iOS (2026-11-16): H&M "Loose-Fit Scuba Hooded Jacket"
  // is classified as subtype=jacket, and "hooded" bypassed the historical
  // hoodie-only filter. Catch visibly hooded outerwear from merchant titles
  // without banning ordinary, unhooded jackets and blazers.
  return descriptor?.subtype === 'hoodie' ||
    /\bhood(?:ies|ie|y|ed)\b|худи|с капюшоном/i.test(title)
    ? 'quiet_luxury_hoodie_mismatch' : null;
}

/** A basic jersey tee can be styled for Old Money, but is not the
 * strongest default hero when collared shirts and fine knitwear exist.
 * A bounded ranking preference, NOT a hidden exclusion or user budget.
 * Deliberately requested tees, refined fabrics and other styles are intact.
 */
export function quietLuxuryBasicTeePenaltyForLook(items, context) {
  if (context?.sourceMode !== 'catalog' || context?.style !== 'old_money' ||
      !/\b(casual|weekend|outing|brunch)\b|повседнев|выходн|прогулк/i.test(
        `${context.occasion || ''} ${context.request || ''}`) ||
      /\b(t[- ]?shirts?|tees?|jersey tee)\b|футболк/i.test(String(context.request || ''))) return 0;
  const top=(items || []).find(item=>item?.macroCategory==='top');
  if (!top) return 0;
  const title=String(top.name || '');
  if (describeGarment(top).subtype!=='t-shirt' && !/\b(t[- ]?shirts?|tees?)\b/i.test(title)) return 0;
  // Known knit/silk/merino construction can be a refined jersey base.
  if (/\b(merino|cashmere|silk|fine[ -]?knit|ribbed knit)\b/i.test(title)) return 0;
  const layer=(items || []).find(item=>item?.macroCategory==='outerwear');
  const refinedLayer=layer && /^(blazer|cardigan|coat)$/.test(describeGarment(layer).subtype);
  return refinedLayer ? 0.025 : 0.065;
}

/** Do not market a hoodie as a cardigan simply because the reference photo
 * requested a cardigan and the rest of the pieces look pleasant together.
 * Named garment directions must be substantiated by the actual product.
 */
export function namedCardiganBriefMismatch(items, brief, context, requiredIds = []) {
  if(context?.sourceMode !== 'catalog' || requiredIds?.length ||
      !/\bcardigan\b/i.test(String(brief?.name || '')) ||
      !brief?.roles?.outerwear?.includes('cardigan')) return false;
  const layer = (items || []).find(item => item?.macroCategory === 'outerwear');
  return !layer || describeGarment(layer).subtype !== 'cardigan';
}

function makeFashionScorer(context, reference, recentSignatures, extras = {}) {
  const contextScores = new WeakMap(), personalScores = new WeakMap(), coherent = new Map();
  const feedbackScores = new WeakMap(), tasteAffinityItemScores = new WeakMap(), softPenalties = new WeakMap();
  const relaxedLevel = Number.isInteger(extras.relaxedLevel) ? extras.relaxedLevel : 0;
  const allowSparsePartialSlots = extras.allowSparsePartialSlots === true;
  const dna = extras.personalStyleDna || null;
  const tasteProfile = extras.tasteProfile?.active ? extras.tasteProfile : null;
  const taste = personalTaste(dna ? {
    ...(context.preferences || {}),
    personalStyleDna: dna,
    appearance: dna.appearance,
    body: dna.body,
    presentation: dna.presentation,
    ownedWardrobe: dna.ownedWardrobeDna,
  } : context.preferences);
  // Photo Director owns the aesthetic decision in the isolated catalog canary.
  // Keep actual owner exclusions, activity, weather, provenance and formal
  // safety. Older clients and wardrobe/mixed modes retain old behavior.
  const modelOwnsTaste = extras.photoDirectorEnabled === true && context.sourceMode === 'catalog';
  const feedbackTaste = extras.feedbackTaste?.active ? extras.feedbackTaste : null;
  const lockedIds = new Set((extras.requiredIds || []).map(String));
  // Evidence about this retrieval's admitted shoe pool, collected during
  // prepare() before any look is ranked: the footwear-register tie-back may
  // only fire when at least one non-trainer shoe survived every admission
  // gate for this context, so a trainer-only feasible pool pays nothing.
  const shoePool = { trainer: 0, nonTrainer: 0 };
  return {
    prepare(item) {
      const isLocked = lockedIds.has(String(item?.id || ''));
      if (isNonOutfitItem(item)) return null;
      if (relaxedLevel === 0 && visualAdmissionReason(item)) return null;
      if (relaxedLevel >= 1 && !isLocked && visualAdmissionReason(item)) return null;
      const prepared = prepareGarment(item.color ? item : { ...item, color: undefined }), descriptor = describeGarment(prepared);
      if (relaxedLevel === 0) {
        if (workoutItemTruthReason(prepared, context) ||
            freezingCatalogVestReason(prepared, context) ||
            rejectForRequestIntent(prepared, context.request, context.weather) ||
            (item.macroCategory !== 'dress' && descriptor.slot !== item.macroCategory) ||
            descriptor.productKind === 'complete-suit' ||
            garmentContextReason(prepared, context,
              {deferStylistic:modelOwnsTaste}) ||
            rejectForClimate(prepared, context.weather) ||
            (!isLocked &&
              extremeUnrequestedCatalogPriceReason(prepared, extras.priceProfile, context)) ||
            (!modelOwnsTaste && (
              (!isLocked &&
                rejectUnrequestedOfficeRegisterPiece(prepared, context)) ||
              rejectForStyleOccasion(prepared, context.style, context.occasion) ||
              rejectForUnsuitableDateNight(descriptor, context, prepared) ||
              rejectQuietSmartLeisureLayer(descriptor, context, prepared) ||
              quietLuxuryHoodieReason(prepared, descriptor, context) ||
              rejectUnrequestedRivieraPiece(descriptor, context, prepared) ||
              rejectPolishedContextMismatch(descriptor, context, prepared)
            ))) return null;
      } else {
        // Progressive best-match fallback (Tier 2+): preserve structural truth and
        // non-garment safety, while converting style/occasion/climate/preference
        // mismatches into bounded scoring penalties so the closest real match wins.
        if (!isLocked && descriptor.productKind === 'complete-suit') return null;
        if (!isLocked && item.macroCategory !== 'dress' && !item._sparsePromotedFrom &&
            descriptor.slot !== 'unknown' && descriptor.slot !== item.macroCategory) return null;
        let penalty = 0;
        if (workoutItemTruthReason(prepared, context)) penalty += 0.14;
        if (freezingCatalogVestReason(prepared, context)) penalty += 0.12;
        if (rejectForRequestIntent(prepared, context.request, context.weather)) penalty += 0.10;
        if (garmentContextReason(prepared, context, { deferStylistic: false })) penalty += 0.10;
        if (rejectForClimate(prepared, context.weather)) penalty += 0.12;
        if (!isLocked && rejectUnrequestedOfficeRegisterPiece(prepared, context)) penalty += 0.06;
        if (rejectForStyleOccasion(prepared, context.style, context.occasion)) penalty += 0.10;
        if (rejectForUnsuitableDateNight(descriptor, context, prepared)) penalty += 0.08;
        if (rejectQuietSmartLeisureLayer(descriptor, context, prepared)) penalty += 0.06;
        if (quietLuxuryHoodieReason(prepared, descriptor, context)) penalty += 0.06;
        if (rejectUnrequestedRivieraPiece(descriptor, context, prepared)) penalty += 0.06;
        if (rejectPolishedContextMismatch(descriptor, context, prepared)) penalty += 0.06;
        softPenalties.set(prepared, Math.min(0.45, penalty));
      }
      if (descriptor.slot === 'shoes') {
        shoePool[trainerFootwearDescriptor(descriptor, prepared) ? 'trainer' : 'nonTrainer'] += 1;
      }
      const personal = evaluatePersonalItem(prepared, descriptor, taste);
      const feedback = evaluateFeedbackItem(prepared, feedbackTaste);
      // An explicitly locked owned item is a direct user instruction. Brand
      // avoidance must not silently discard that anchor. All other garments
      // respect opted-in brand exclusions before ranking.
      if (personal.blocked && !isLocked) {
        if (relaxedLevel === 0) return null;
        softPenalties.set(prepared, Math.min(0.45, (softPenalties.get(prepared) || 0) + 0.18));
      }
      contextScores.set(prepared, scoreGarmentForContext(prepared, context));
      personalScores.set(prepared, personal.score);
      feedbackScores.set(prepared, feedback.score);
      if (tasteProfile) {
        tasteAffinityItemScores.set(
          prepared,
          scoreItemTasteAffinity(prepared, prepared.macroCategory, tasteProfile).score,
        );
      }
      return prepared;
    },
    family(item) {
      const d = describeGarment(item);
      return [d.subtype, d.color, d.volume, d.pattern, d.texture].join('|');
    },
    rankItem(item, brief) {
      // Brief-led seeds: the brief's roles decide which items represent this
      // concept; context fit orders within that space. A context-led seed
      // (0.45 for every brief) builds the same pool for every concept and
      // the decks converge on one set of heroes.
      const d = describeGarment(item);
      const briefSlotRoles = brief?.roles?.[item.macroCategory] || [];
      return (briefSlotRoles.includes(normalized(item.subtype)) ||
          briefSlotRoles.includes(normalized(d.subtype)) ? 0.55 : 0)
        + 0.30 * (contextScores.get(item) || 0)
        // Preserve proven coarse-palette seeds (light, dark, earth) and only
        // add a small exact-hue preference when those seeds do not apply.
        + ((brief?.palette || []).includes(normalized(d.color)) ? 0.15 :
          (!extras.budgeted && !extras.requiredIds?.length &&
            verifiedPaletteMatch(item, brief?.palette || []) === true ? 0.02 : 0))
        + 0.70 * (personalScores.get(item) || 0)
        + FEEDBACK_ITEM_SEED_WEIGHT * (feedbackScores.get(item) || 0)
        + (tasteProfile && (!feedbackTaste?.active || ((tasteProfile.counts?.savedOutfits || 0) + (tasteProfile.counts?.wearLogs || 0) + (tasteProfile.counts?.brandClicks || 0)) > 0)
          ? 0.35 * (tasteAffinityItemScores.get(item) || 0) : 0)
        + (context.sourceMode === 'catalog' && !extras.budgeted &&
          !lockedIds.has(String(item.id)) && !explicitlyRequestsLuxury(context)
          ? unbudgetedPriceSeedAdjustment(item,extras.priceProfile) : 0)
        - (relaxedLevel >= 1 ? 0.65 * (softPenalties.get(item) || 0) : 0);
    },
    rankLook(items, brief) {
      if (relaxedLevel === 0 && !modelOwnsTaste && namedCardiganBriefMismatch(items, brief, context, extras.requiredIds || [])) return null;
      const identity = JSON.stringify([brief?.id || null, ...items.map(({ id }) => id).sort()]);
      if (coherent.has(identity)) return coherent.get(identity);
      const assessment = outfitCoherence(items, context);
      // Leave whole-outfit AESTHETIC clashes to the visual fashion judge in
      // model-led mode. Physical winter/summer mismatch and structural
      // defects still cannot enter the paid model slate.
      const criticalWeatherConflict=assessment.reasons.includes('insulated_layer_with_summer_footwear');
      const hasLockedInLook = items.some((it) => lockedIds.has(String(it.id)));
      const duplicateItem = items.some((item, index) => items.slice(0, index).some((other) => sameProduct(item, other)));
      if (duplicateItem || (!allowSparsePartialSlots && outfitStructureReason(items, false))) {
        coherent.set(identity, null);
        return null;
      }
      if (relaxedLevel === 0) {
        if ((!modelOwnsTaste && (!assessment.valid || rejectUnpolishedDateNightLook(items, context))) ||
            (modelOwnsTaste && criticalWeatherConflict)) {
          coherent.set(identity, null);
          return null;
        }
      } else if (relaxedLevel === 1 && criticalWeatherConflict && !hasLockedInLook) {
        coherent.set(identity, null);
        return null;
      }
      const softCoherencePenalty = relaxedLevel >= 1 && !assessment.valid
        ? Math.min(0.30, 0.08 * Math.max(1, assessment.reasons.length))
        : 0;
      const itemSoftPenalty = relaxedLevel >= 1
        ? items.reduce((sum, it) => sum + (softPenalties.get(it) || 0), 0) / Math.max(1, items.length)
        : 0;
      const { dimensions } = assessment;
      // The shared judge exposes competing-pattern evidence before its color
      // pass can replace the palette dimension. Keep that penalty in S6.
      const palette = assessment.evidence.includes('competing_upper_patterns')
        ? Math.min(dimensions.palette, 0.55) : dimensions.palette;
      const unlayered = !items.some((item) => item.macroCategory === 'outerwear');
      // outfitCoherence score is the mean of its 7 dimensions. With no
      // outerwear there is no layer relationship to judge, so where the
      // request permits an unlayered look the neutral prior is excluded from
      // both the mean and the min() — otherwise every three-piece look pays
      // a systematic ~0.05 tax against layered looks before style is weighed.
      const layerApplies = !(unlayered && extras.layerOptional);
      const compatibility = layerApplies
        ? (assessment.score * 7 - dimensions.palette + palette) / 7
        : (assessment.score * 7 - dimensions.layer - dimensions.palette + palette) / 6;
      const weakLink = layerApplies
        ? Math.min(dimensions.layer, dimensions.footwear, dimensions.proportion, palette)
        : Math.min(dimensions.footwear, dimensions.proportion, palette);
      const affinity = referenceAffinity(items, reference);
      const referenceFit = affinity
        ? .55 * affinity.roleFit + .15 * (affinity.paletteFit ?? .5)
          + .15 * (affinity.slotColorFit ?? affinity.paletteFit ?? .5) + .15 * Number(affinity.layerFit) : .5;
      // Unbudgeted requests get a soft, evidence-based premium dampener —
      // never a reject. Budgeted requests already hard-filter in admit().
      const pricing = extras.budgeted || !extras.priceProfile || explicitlyRequestsLuxury(context)
        ? { penalty: 0, flagged: 0 }
        : pricePenaltyForLook(items, extras.priceProfile);
      // Bounded merchant-offer staleness dampener (gate F): reorders near-ties
      // toward verifiably recent price evidence, never a gate.
      const freshness = priceFreshnessPenaltyForLook(items);
      const descriptions = items.map(describeGarment);
      // Elevated-register footwear tie-back: a tiny, evidence-checked nudge
      // toward dress shoes at quiet styles on dressed occasions, only when
      // non-trainer shoes demonstrably passed admission for this context.
      const registerPenalty = footwearRegisterPenaltyForLook(
        items, descriptions, context, shoePool.nonTrainer > 0);
      const basePolishPenalty = elevatedBasePolishPenaltyForLook(items, descriptions, context);
      const quietTeePenalty = quietLuxuryBasicTeePenaltyForLook(items, context);
      const personal = evaluatePersonalLook(
        items.map((item, index) => ({ item, descriptor: descriptions[index] })), taste);
      // Explicit-feedback taste (gate D): a capped, decayed adjustment from
      // this user's own thumbs rows, applied AFTER every hard gate. The
      // candidate's generating brief id is the native concept slug the deck
      // displays, which is exactly the concept id feedback is written under.
      const feedback = evaluateFeedbackLook(
        items, brief?.id, feedbackTaste,
        // The client already persists this versioned semantic five-field
        // vector for every rated outfit. Transfer an explicit preference to
        // similarly styled replacement SKUs instead of overfitting to ids.
        feedbackTaste?.active ? outfitStylingFeatures(items, context.anchorId) : undefined,
      );
      // This phase is explicitly for New Clothing. Do not perturb owned
      // wardrobe or mixed-source ranking until their source-mix and anchor
      // acceptance gates have dedicated editorial calibration.
      const editorial = context.sourceMode === 'catalog'
        ? evaluateEditorialQuality({
            dimensions: { ...dimensions, palette },
            descriptors: descriptions,
            context,
            hasLayer: !unlayered,
          })
        : { score: null, adjustment: 0, evidence: [], version: EDITORIAL_QUALITY_VERSION };
      // A look also needs to look like the concept that nominated it.
      // Previously ranking ignored its generating brief, so an identical
      // generic capsule scored the same for every distinct fashion direction.
      const conceptFidelity = context.sourceMode === 'catalog' && !extras.requiredIds?.length
        ? evaluateConceptFidelity(items, brief, { requiredIds: extras.requiredIds })
        : { version: CONCEPT_FIDELITY_VERSION, score:null, adjustment:0,
          roleFit:null, paletteFit:null, mismatchedSlots:[] };
      const finish = context.sourceMode === 'catalog'
        ? evaluateFashionFinish({ items, descriptors:descriptions, context,
            requiredIds:extras.requiredIds || [] })
        : { version:FASHION_FINISH_VERSION,active:false,adjustment:0,evidence:[] };
      const fashionQuality = evaluateFashionQuality(
        { items, fashion: { dimensions: { ...dimensions, palette } } },
        { ...context, requiredIds:extras.requiredIds || [] }
      );
      const slotColors = {};
      for (let idx = 0; idx < items.length; idx++) {
        const it = items[idx];
        const col = it?.color && it.color !== 'unknown' ? it.color : descriptions[idx]?.color;
        if (col && col !== 'unknown' && it?.macroCategory) slotColors[it.macroCategory] = col;
      }
      const colorTheory = scoreOutfitColorTheory(slotColors, dna);
      const thermalItems = items.map((it) => scoreThermalSuitability(it, context.weather));
      const thermalSuitability = thermalItems.length
        ? Number((thermalItems.reduce((sum, r) => sum + (Number.isFinite(r?.score) ? r.score : 0.75), 0) / thermalItems.length).toFixed(4))
        : null;
      const tasteAffinity = tasteProfile
        ? scoreLookTasteAffinity({ items, conceptId: brief?.id }, tasteProfile)
        : null;
      const hasImplicitOrDirectTaste = Boolean(
        tasteProfile?.active && (
          !feedbackTaste?.active ||
          ((tasteProfile.counts?.savedOutfits || 0) + (tasteProfile.counts?.wearLogs || 0) + (tasteProfile.counts?.brandClicks || 0)) > 0
        ),
      );
      const hasRichDna = Boolean(
        dna && (
          (dna.appearance?.consentGranted === true && dna.appearance?.skinUndertone && dna.appearance?.skinUndertone !== 'unknown') ||
          dna.body?.hasExplicitBodyEvidence === true
        ),
      );
      const colorTheoryDelta = hasRichDna
        ? Math.max(-0.04, Math.min(0.04, ((colorTheory?.score ?? 0.75) - 0.72) * 0.15))
        : 0;
      const thermalDelta = hasRichDna && Number.isFinite(thermalSuitability)
        ? Math.max(-0.04, Math.min(0.04, (thermalSuitability - 0.75) * 0.15))
        : 0;
      const tasteDelta = hasImplicitOrDirectTaste && tasteAffinity?.active
        ? Math.max(-0.25, Math.min(0.25, tasteAffinity.score - (feedbackTaste?.active ? feedback.adjustment : 0)))
        : 0;
      const rawScore = .68 * compatibility + .22 * weakLink + .10 * referenceFit +
        personal.adjustment + editorial.adjustment + feedback.adjustment + finish.adjustment +
        // This was computed and published in diagnostics but silently
        // omitted from ranking. With reference-led NVIDIA judging, the
        // shortlist must prefer garments that actually match the brief.
        conceptFidelity.adjustment + fashionQuality.adjustment +
        colorTheoryDelta + thermalDelta + tasteDelta -
        recentStylingPenalty(items, recentSignatures) - pricing.penalty - freshness -
        registerPenalty - basePolishPenalty - quietTeePenalty -
        softCoherencePenalty - 0.55 * itemSoftPenalty;
      const result = {
        score: relaxedLevel >= 1 ? Math.max(0.05, rawScore) : rawScore,
        dimensions: { ...dimensions, palette },
        unbudgetedPricePenalty: pricing.penalty,
        colorTheory,
        thermalSuitability,
        ...(tasteAffinity ? { tasteAffinity } : {}),
        evidence: pricing.flagged || freshness > 0 || registerPenalty > 0 || basePolishPenalty > 0 || quietTeePenalty > 0
          ? [...assessment.evidence,
            ...(pricing.flagged ? ['unbudgeted_premium_selection_dampened'] : []),
            ...(freshness > 0 ? ['stale_price_evidence_dampened'] : []),
            ...(registerPenalty > 0 ? ['trainer_footwear_register_dampened'] : []),
            ...(basePolishPenalty > 0 ? ['casual_base_elevated_context_dampened'] : []),
            ...(quietTeePenalty > 0 ? ['quiet_luxury_basic_tee_dampened'] : [])]
          : assessment.evidence,
        referenceMetadata: affinity,
        editorial,
        finish,
        fashionQuality,
        qualityAdjustmentApplied: Boolean(fashionQuality.active),
        conceptFidelity,
        imageSupportedItems: items.filter((item) =>
          describeGarment(item).evidence.some((entry) => entry.startsWith('image:'))).length,
        personalization: {
          adjustment: personal.adjustment,
          matchedItems: personal.matchedItems,
          matches: personal.matches,
          // Present only when explicit feedback actually influences this look.
          ...(feedback.adjustment !== 0 || feedback.matches.length ? {
            feedback: {
              version: FEEDBACK_TASTE_VERSION,
              adjustment: feedback.adjustment,
              likedItems: feedback.likedItems,
              dislikedItems: feedback.dislikedItems,
              matches: feedback.matches,
            },
          } : {}),
        },
      };
      coherent.set(identity, result);
      return result;
    },
  };
}

// Keep the exact same budget / coherence / identity-admitted candidates.
// Selection, rather than cosmetic labels, now owns three styling directions.
function creativeMetrics(context) {
  return {
    featuresOf: (look) => outfitStylingFeatures(look.items, context.anchorId),
    featureDistance: stylingFeatureDistance,
    overlap: overlaps,
    singleCurrencyBonus,
    requiredIds: context.requiredIds || [],
  };
}

/**
 * Maximum size of a pairwise independent outfit deck. Deliberately bounded
 * to the <=8 garment-group candidates chosen for one NVIDIA review. A
 * different SKU, jacket color or title alone does not prove a new direction:
 * use the same structural rule as the final model-approved selection.
 */
export function visualArchitectureCapacity(looks, requiredIds = []) {
  if (!Array.isArray(looks) || looks.length > MAX_VISUAL_CANDIDATES) return 0;
  let maximum = 0;
  const walk = (index, selected) => {
    if (selected.length > maximum) maximum = selected.length;
    if (index === looks.length || maximum === 3) return;
    const candidate = looks[index];
    if (selected.every(other => independentOutfitDirection(candidate, other, requiredIds))) {
      walk(index + 1, [...selected, candidate]);
    }
    walk(index + 1, selected);
  };
  walk(0, []);
  return Math.min(3, maximum);
}

/** Number of different 3-look sets the approved-photo selector could form
 * if ALL candidates passed the visual quality gate. Maximizing this before
 * inference creates actual replacement options, not a row of clones. Bounded
 * at eight candidates (56 triples) and uses the final pairwise rule unchanged.
 */
export function visualProductUniqueTripleCount(looks, requiredIds = []) {
  if (!Array.isArray(looks) || looks.length > MAX_VISUAL_CANDIDATES) return 0;
  const pinned=new Set((requiredIds||[]).map(String));
  const shares=(a,b)=>(a?.items||[]).some(item=>
    !pinned.has(String(item.id)) && (b?.items||[]).some(other=>
      !pinned.has(String(other.id)) && sameProduct(item,other)));
  let count=0;
  for(let a=0;a<looks.length;a++)for(let b=a+1;b<looks.length;b++){
    if(shares(looks[a],looks[b]) || !independentOutfitDirection(looks[a],looks[b],requiredIds))continue;
    for(let c=b+1;c<looks.length;c++){
      if(!shares(looks[a],looks[c]) && !shares(looks[b],looks[c]) &&
        independentOutfitDirection(looks[a],looks[c],requiredIds) &&
        independentOutfitDirection(looks[b],looks[c],requiredIds))count++;
    }
  }
  return count;
}

/**
 * Put at least one independent, product-unique TRIPLE into the expensive
 * photo-review slate whenever the admitted catalog can support it.
 *
 * The Fashion Director's six ranked choices are strongly preferred, but its
 * output alone is not proof that those choices can coexist as three distinct
 * outfits (its original prompt could not see repeated SKUs). This bounded
 * optimization only assembles already admissible looks; the actual photo
 * critic retains sole authority to approve them. No hidden third-card fill.
 */
export function chooseIndependentPhotoReviewTrio(looks, modelChoices = [], requiredIds = [], metrics) {
  if (!Array.isArray(looks) || !Array.isArray(modelChoices)) return [];
  const pool=looks.slice(0,72).filter(look=>Array.isArray(look?.items) &&
    Number.isFinite(look.fashion?.score));
  if(pool.length<3)return [];
  const preferred=new Map(modelChoices.map((look,i)=>[look.id,i]));
  const pinned=new Set((requiredIds||[]).map(String));
  const eligible=(a,b)=>{
    if(!independentOutfitDirection(a,b,requiredIds))return false;
    if(a.items.some(x=>!pinned.has(String(x.id)) && b.items.some(y=>
      !pinned.has(String(y.id)) && sameProduct(x,y))))return false;
    if(metrics && directionDifference(a,b,metrics.featuresOf,metrics.featureDistance).distance<0.12)
      return false;
    return true;
  };
  const edges=Array.from({length:pool.length},()=>new Uint8Array(pool.length));
  for(let i=0;i<pool.length;i++)for(let j=i+1;j<pool.length;j++)
    edges[i][j]=eligible(pool[i],pool[j])?1:0;
  let winner=null,best=-Infinity;
  for(let i=0;i<pool.length;i++)for(let j=i+1;j<pool.length;j++){
    if(!edges[i][j])continue;
    for(let k=j+1;k<pool.length;k++){
      if(!edges[i][k]||!edges[j][k])continue;
      const trio=[pool[i],pool[j],pool[k]];
      const modelBonus=trio.reduce((sum,look)=>sum+(preferred.has(look.id)?
        0.22+0.06*(1-preferred.get(look.id)/Math.max(1,modelChoices.length)):0),0);
      const archetypes=new Set(trio.map(x=>outerwearArchetype(x,requiredIds)).filter(Boolean));
      const quality=trio.reduce((sum,x)=>sum+x.fashion.score,0);
      const utility=quality+modelBonus+0.12*archetypes.size;
      if(utility>best){best=utility;winner=trio;}
    }
  }
  return winner||[];
}

/**
 * Build a PHOTO-REVIEW PORTFOLIO, not six stylistically identical model
 * favorites. When three independent whole looks exist, keep them as
 * foundation; then spend remaining scarce NVIDIA slots on strong,
 * product-unique and structurally distinct alternatives. Every input still
 * comes from the server-vetted shortlist; no look is approved here.
 */
export function assembleIndependentVisualPortfolio(
  looks, modelChoices = [], requiredIds = [], metrics, limit = MAX_VISUAL_CANDIDATES,
) {
  if(!Array.isArray(looks)||!Array.isArray(modelChoices)||
      !Number.isInteger(limit)||limit<3||limit>MAX_VISUAL_CANDIDATES)return [];
  const pool=looks.slice(0,72).filter(x=>Array.isArray(x?.items)&&
    Number.isFinite(x.fashion?.score));
  const core=chooseIndependentPhotoReviewTrio(pool,modelChoices,requiredIds,metrics);
  const selected=[...core], ids=new Set(selected.map(x=>x.id));
  const nominated=new Set(modelChoices.map(x=>x.id));
  const pinned=new Set((requiredIds||[]).map(String));
  const sharesProduct=(a,b)=>a.items.some(item=>!pinned.has(String(item.id)) &&
    b.items.some(other=>!pinned.has(String(other.id))&&sameProduct(item,other)));
  // Skip weak one-off concepts before expensive vision when strong, fully
  // documented alternatives exist in the same current inventory.
  const ceiling=Math.max(...pool.map(x=>x.fashion.score));
  while(selected.length<limit){
    let next=null,best=-Infinity;
    const currentTriples=visualProductUniqueTripleCount(selected,requiredIds);
    for(let pass=0;pass<3&&!next;pass++){
      for(const look of pool){
        if(ids.has(look.id)||look.fashion.score < ceiling-(pass===2?0.25:0.20))continue;
        const shared=selected.filter(x=>sharesProduct(x,look)).length;
        const independent=selected.filter(x=>
          independentOutfitDirection(x,look,requiredIds)).length;
        const minDiff=metrics&&selected.length?Math.min(...selected.map(x=>
          directionDifference(x,look,metrics.featuresOf,metrics.featureDistance).distance)):1;
        if(pass===0 && (shared>0||independent!==selected.length||minDiff<0.12))continue;
        if(pass===1 && (shared>0||independent===0))continue;
        if(pass===2 && selected.length&&independent===0)continue;
        const layer=outerwearArchetype(look,requiredIds);
        const existingLayers=new Set(selected.map(x=>outerwearArchetype(x,requiredIds)));
        const confidentPhotos=look.items.filter(x=>currentVisual(x)).length/
          Math.max(1,look.items.length);
        const hypothetical=[...selected,look];
        // Optimize actual independently combinable TRIPLES rather than
        // incidental color/role novelty. The previous selection spent paid
        // review slots on 5 individually approved training outfits but had
        // only 2 mutually compatible complete cards after an NVIDIA veto.
        // A marginal three-look combination provides a real replacement
        // option. A robust portfolio should also retain triples when any
        // one candidate is rejected by photo judgement.
        const tripleGain=visualProductUniqueTripleCount(
          hypothetical,requiredIds)-currentTriples;
        const afterOneVeto=visualPortfolioSingleVetoResilience(
          hypothetical,requiredIds);
        const resilience=0.028*Math.min(14,tripleGain)+
          0.011*Math.min(12,afterOneVeto);
        const score=look.fashion.score +
          (nominated.has(look.id)?0.07:0) +
          (layer&&!existingLayers.has(layer)?0.065:0) +
          0.035*confidentPhotos +
          0.025*independent + resilience -
          0.4*shared;
        if(score>best){best=score;next=look;}
      }
    }
    if(!next)break;
    selected.push(next);ids.add(next.id);
  }
  // If the catalog genuinely lacks an independent triple, preserve the
  // model shortlist for an honest partial visual review; no fake 3-card fill.
  if(!core.length)return modelChoices.slice(0,limit);
  return selected;
}

/** Formal tuxedo/suit requests constrain permissible garment architecture.
 * If every genuinely formal option has the same shirt/blazer/trouser/oxford
 * roles, the ordinary pre-photo architecture test is correctly inconclusive,
 * NOT proof that the photographed styles are identical. Reserve 8 independent
 * REAL merchandise sets for the photo critic to inspect; the final three
 * still need actual-photo evidence of a jacket shift plus a second core
 * apparel color shift.
 * No extra provider calls, no SKU invention, no unreviewed third card.
 */
export function assembleFormalPhotoProbePortfolio(
  looks, modelChoices = [], requiredIds = [], limit = MAX_VISUAL_CANDIDATES,
) {
  if(!Array.isArray(looks)||!Array.isArray(modelChoices)||
      !Number.isInteger(limit)||limit<3||limit>MAX_VISUAL_CANDIDATES)return [];
  const pinned=new Set((requiredIds||[]).map(String));
  const pool=looks.slice(0,72).filter(x=>Array.isArray(x?.items)&&
    Number.isFinite(x.fashion?.score) && ['top','outerwear','bottom','shoes'].every(slot=>
      x.items.some(item=>item.macroCategory===slot)));
  const disjoint=(a,b)=>!(a.items||[]).some(item=>
    !pinned.has(String(item.id)) && (b.items||[]).some(other=>
      !pinned.has(String(other.id))&&sameProduct(item,other)));
  const chosenByAI=new Map(modelChoices.map((look,i)=>[look.id,i]));
  // Only trustworthy current-image observations (or clearly sourced catalog
  // color fields) GUIDE pre-review variety. They never APPROVE a direction.
  const color=(look,slot)=>{
    const item=look.items.find(x=>x.macroCategory===slot);
    if(!item)return null;
    const profile=currentVisual(item),attr=profile?.attributes?.color;
    if(confidentVisual(attr)&&typeof attr.value==='string'&&attr.value!=='unknown')
      return attr.value;
    const raw=String(item.color||'').toLowerCase();
    return raw && raw!=='unknown'&&raw!=='neutral'?raw:null;
  };
  const photoPaletteBonus=trio=>{
    let bonus=0;
    for(const slot of ['outerwear','bottom','top']){
      const colors=trio.map(x=>color(x,slot)).filter(Boolean);
      bonus+=(slot==='top'?0.04:0.075)*new Set(colors).size;
    }
    return bonus;
  };
  let core=null,best=-Infinity;
  // <=72 candidates => <=60k triples, bounded without N+1 SKU searches.
  for(let i=0;i<pool.length;i++)for(let j=i+1;j<pool.length;j++){
    if(!disjoint(pool[i],pool[j]))continue;
    for(let k=j+1;k<pool.length;k++){
      if(!disjoint(pool[i],pool[k])||!disjoint(pool[j],pool[k]))continue;
      const triple=[pool[i],pool[j],pool[k]];
      const utility=triple.reduce((sum,look)=>sum+look.fashion.score+
        (chosenByAI.has(look.id)?0.09:0),0)+photoPaletteBonus(triple);
      if(utility>best){best=utility;core=triple;}
    }
  }
  if(!core)return []; // Never claim availability when exact SKU choice is thin.
  const result=[...core],ids=new Set(core.map(x=>x.id));
  while(result.length<limit){
    let next=null,highest=-Infinity;
    for(const candidate of pool){
      if(ids.has(candidate.id)||!result.every(x=>disjoint(x,candidate)))continue;
      const newPhotoPalette=photoPaletteBonus([...result,candidate])-
        photoPaletteBonus(result);
      const novelty=0.04*['outerwear','bottom'].filter(slot=>{
        const c=color(candidate,slot);
        return c&&!result.some(x=>color(x,slot)===c);
      }).length;
      const score=candidate.fashion.score+newPhotoPalette+novelty+
        (chosenByAI.has(candidate.id)?0.09:0);
      if(score>highest){highest=score;next=candidate;}
    }
    if(!next)break;
    result.push(next);ids.add(next.id);
  }
  // Fill remaining paid critique slots with plausible near substitutes only
  // if the independent SKU inventory itself is genuinely exhausted. The
  // final display still forbids reuse unless the user pinned an anchor.
  for(const look of modelChoices){
    if(result.length>=limit)break;
    if(!ids.has(look.id)&&pool.some(x=>x.id===look.id)){
      result.push(look);ids.add(look.id);
    }
  }
  return result;
}

/** Choose a real, SECOND set of formal ensembles only after the whole-look
 * photo critic has failed to approve three from the first wave. Each new
 * outfit uses different actual merchandise from the APPROVED first wave;
 * all remain unreviewed until the independent NVIDIA follow-up.
 * This is a shortlist composition step, not a styling verdict.
 */
export function chooseFormalPhotoRescueCandidates(
  pool, firstBatch, firstApproved, requiredIds=[], limit=4,
) {
  if(!Array.isArray(pool)||!Array.isArray(firstBatch)||!Array.isArray(firstApproved)||
    !Number.isInteger(limit)||limit<1||limit>4)return [];
  const judged=new Set(firstBatch.map(x=>x?.id));
  const pinned=new Set((requiredIds||[]).map(String));
  const shares=(a,b)=>(a?.items||[]).some(item=>
    !pinned.has(String(item.id))&&(b?.items||[]).some(other=>
      !pinned.has(String(other.id))&&sameProduct(item,other)));
  const eligible=pool.filter(x=>x?.id&&!judged.has(x.id)&&
    Number.isFinite(x?.fashion?.score) && Array.isArray(x?.items)&&
    firstApproved.every(a=>!shares(x,a)));
  // A new source-verified portfolio of actual suits (not a synthetic third).
  const probe=assembleFormalPhotoProbePortfolio(eligible,[],requiredIds,Math.max(3,limit));
  if(probe.length>=1)return probe.slice(0,limit);
  // Sparse real inventory: one or two independent outfits can still improve
  // the final collection; never reintroduce a rejected first-wave garment.
  const chosen=[];
  for(const look of eligible.sort((a,b)=>b.fashion.score-a.fashion.score)){
    if(chosen.every(other=>!shares(look,other))){
      chosen.push(look);
      if(chosen.length>=limit)break;
    }
  }
  return chosen;
}

/** Enumerate EXACTLY feasible complete decks from the independent NVIDIA
 * verdicts before asking the final AI to make an artistic portfolio decision.
 * The AI sees only opaque L- and F-tokens. Every 3/2/1-look menu entry has
 * already passed actual-photo quality, permitted SKU uniqueness, wardrobe
 * anchors, visual novelty and (when applicable) photographed formal-palette
 * proof. Do not ask the model for impossible combinations then reject it.
 */
export function verifiedPhotoEditorialPortfolios(
  approvedLooks,critiques,reviewOptions,{triples=24,pairs=12,singles=4}={},
){
  if(!Array.isArray(approvedLooks)||!Array.isArray(critiques)||
     approvedLooks.length>MAX_VISUAL_CANDIDATES)return [];
  const quality=new Map(critiques.map(r=>[r.candidateId,
    (Number(r.visualCohesion)||0)+(Number(r.styleFit)||0)+
    (Number(r.occasionFit)||0)+(Number(r.formalityFit)||0)]));
  // At most C(8,3)+C(8,2)+C(8,1)=92 exact short-list replays.
  // These are local pure portfolio checks, NOT extra NVIDIA inferences.
  const groups={3:[],2:[],1:[]};
  for(let i=0;i<approvedLooks.length;i++){
    groups[1].push([i]);
    for(let j=i+1;j<approvedLooks.length;j++){
      groups[2].push([i,j]);
      for(let k=j+1;k<approvedLooks.length;k++)groups[3].push([i,j,k]);
    }
  }
  const candidates=[];
  for(const size of [3,2,1])for(const inds of groups[size]){
    const shortlist=inds.map(n=>approvedLooks[n]);
    const verified=selectVisualDeck({
      generationVersion:'s6-photo-editor-proof',shortlist,
      diagnostics:{},
    },critiques,{...reviewOptions,target:shortlist.length,
      onCritiques:undefined});
    if(verified.outfits.length!==shortlist.length||
      !shortlist.every(x=>verified.outfits.some(y=>y.id===x.id)))continue;
    candidates.push({
      size,
      indices:verified.outfits.map(x=>approvedLooks.findIndex(y=>y.id===x.id)),
      strength:shortlist.reduce((sum,x)=>sum+(quality.get(x.id)||0),0)/
        shortlist.length,
    });
  }
  const menu=[];
  for(const size of [3,2,1]){
    const cap=size===3?triples:size===2?pairs:singles;
    const choice=candidates.filter(c=>c.size===size)
      .sort((a,b)=>b.strength-a.strength||
        a.indices.join(',').localeCompare(b.indices.join(',')))
      .slice(0,cap);
    for(const c of choice){
      menu.push({
        portfolioToken:'F'+String(menu.length).padStart(2,'0'),
        orderedLooks:c.indices.map(n=>'L'+String(n).padStart(2,'0')),
        size:c.size,
      });
    }
  }
  return menu;
}

/** How many independent triples survive the worst *single* photo veto?
 * Zero means the eight-candidate slate still has a fragile one-SKU bottleneck.
 * Uses the EXACT final independent-product deck feasibility semantics.
 */
export function visualPortfolioSingleVetoResilience(looks, requiredIds = []) {
  if(!Array.isArray(looks)||looks.length<4||looks.length>MAX_VISUAL_CANDIDATES)return 0;
  return Math.min(...looks.map((_,i)=>visualProductUniqueTripleCount(
    looks.filter((_,j)=>j!==i),requiredIds)));
}

export function visualRescueTripleCount(looks, requiredIds = []) {
  if (!Array.isArray(looks) || looks.length > MAX_VISUAL_CANDIDATES) return 0;
  let count = 0;
  for (let a = 0; a < looks.length; a++) {
    for (let b = a + 1; b < looks.length; b++) {
      if (!independentOutfitDirection(looks[a], looks[b], requiredIds)) continue;
      for (let c = b + 1; c < looks.length; c++) {
        if (independentOutfitDirection(looks[a], looks[c], requiredIds) &&
            independentOutfitDirection(looks[b], looks[c], requiredIds)) count++;
      }
    }
  }
  return count;
}

/**
 * Eight visual assessments must have a chance to yield three genuinely
 * different looks. If the three initially chosen cards contain structural
 * twins, pick the spare which unlocks the biggest independent subset; after
 * that prefer whole-look fashion quality over maximal novelty. All options
 * have already passed exact SKU/occasion/budget admission and the quality
 * window. NVIDIA retains the ONLY authority to approve displayed looks.
 */
export function rankVisualChallengerPool(entries) {
  return [...entries]
    .sort((a,b) => (b.uniqueTripleGain || 0) - (a.uniqueTripleGain || 0) ||
      (b.rescueGain || 0) - (a.rescueGain || 0) ||
      (b.capacityGain || 0) - (a.capacityGain || 0) ||
      (b.outerwearGain || 0) - (a.outerwearGain || 0) ||
      (b.unseenTop || 0) - (a.unseenTop || 0) ||
      b.look.fashion.score - a.look.fashion.score ||
      b.difference - a.difference || String(a.look.id).localeCompare(String(b.look.id)))
    .map(({look}) => look);
}

function chooseDeck(shortlist, context, excluded = new Set()) {
  return selectCreativeDirectionDeck(
    shortlist.filter(({ id }) => !excluded.has(id)),
    creativeMetrics(context),
  ).looks;
}

const lookSignatureKey = (look) => (look?.items || []).map((it) => String(it?.id || '')).sort().join('|');

/**
 * Fill a best-match deck up to `target` genuinely distinct real outfits when
 * progressive fallback or an explicit anchor leaves strict direction selection
 * short of 3 looks. Never duplicates an exact item set or invents items.
 */
function topUpBestMatchDeck(selected, pool, { target = 3, scoreOf } = {}) {
  const out = [...(selected || [])];
  if (out.length >= target) return out.slice(0, target);
  const rankOf = typeof scoreOf === 'function'
    ? scoreOf
    : (l) => (Number.isFinite(l?.fashion?.score) ? l.fashion.score : -Infinity);
  const seenIds = new Set(out.map((l) => l.id));
  const seenSigs = new Set(out.map(lookSignatureKey));
  const ranked = [...(pool || [])]
    .filter((l) => l && Array.isArray(l.items) && Number.isFinite(rankOf(l)) && !seenIds.has(l.id))
    .sort((a, b) => rankOf(b) - rankOf(a) || String(a.id).localeCompare(String(b.id)));
  for (const minDiff of [2, 1]) {
    for (const candidate of ranked) {
      if (out.length >= target) break;
      const sig = lookSignatureKey(candidate);
      if (seenIds.has(candidate.id) || seenSigs.has(sig)) continue;
      if (out.every((other) => Math.max(candidate.items.length, other.items.length) - overlaps(candidate, other) >= minDiff)) {
        out.push(candidate);
        seenIds.add(candidate.id);
        seenSigs.add(sig);
      }
    }
  }
  return out;
}

function buildFallbackBroadBriefs({ requireLayer = false, allowLayer = true } = {}) {
  const allRoles = {
    top: ['shirt', 'dress_shirt', 'polo', 't_shirt', 'fine_knit', 'sweater', 'blouse', 'unknown'],
    outerwear: ['blazer', 'jacket', 'coat', 'cardigan', 'overshirt', 'bomber', 'hoodie', 'pullover', 'vest', 'unknown'],
    bottom: ['tailored_trouser', 'trouser', 'chino', 'jeans', 'shorts', 'skirt', 'jogger', 'unknown'],
    shoes: ['loafer', 'derby', 'oxford', 'minimal_sneaker', 'sneaker', 'boot', 'chelsea', 'sandal', 'unknown'],
  };
  const primaryPolicy = requireLayer ? 'required' : allowLayer ? 'optional' : 'absent';
  return [
    { id: 'best-match-primary', name: 'Best Match Primary', roles: allRoles, layerPolicy: primaryPolicy, palette: ['navy', 'white', 'beige', 'grey'], silhouette: 'balanced' },
    { id: 'best-match-tonal', name: 'Best Match Tonal', roles: allRoles, layerPolicy: primaryPolicy, palette: ['black', 'charcoal', 'cream', 'brown'], silhouette: 'relaxed' },
    { id: 'best-match-clean', name: 'Best Match Clean', roles: allRoles, layerPolicy: requireLayer ? 'required' : 'absent', palette: ['olive', 'blue', 'tan', 'stone'], silhouette: 'clean' },
  ];
}

function augmentSparseWardrobeTopsFromOuterwear(catalog) {
  const items = Array.isArray(catalog) ? catalog : [];
  const hasTopOrDress = items.some((it) => it && ['top', 'dress'].includes(String(it.macroCategory || '').toLowerCase()));
  if (hasTopOrDress) return items;
  const promoted = [];
  for (const item of items) {
    if (!item || String(item.macroCategory || '').toLowerCase() !== 'outerwear' || item.isShopItem === true) continue;
    promoted.push(Object.freeze({ ...item, macroCategory: 'top', _sparsePromotedFrom: 'outerwear' }));
  }
  return promoted.length ? [...items, ...promoted] : items;
}

async function buildSparseWardrobePartialSlotLooks({ catalog, context, requiredIds = [], hardGate, scorer }) {
  const owned = (Array.isArray(catalog) ? catalog : [])
    .filter((it) => it && it.isShopItem !== true && typeof it.id === 'string' && it.id.trim() &&
      typeof (it.imageUrl || it.image_url) === 'string' && String(it.imageUrl || it.image_url).startsWith('https://'))
    .map((it) => scorer.prepare(it))
    .filter(Boolean);
  if (!owned.length) return { looks: [], missingSlots: ['top', 'bottom', 'shoes'] };
  const bySlot = { top: [], outerwear: [], bottom: [], shoes: [], dress: [] };
  for (const it of owned) {
    const slot = String(it.macroCategory || '').toLowerCase();
    if (bySlot[slot]) bySlot[slot].push(it);
  }
  const missingSlots = ['top', 'bottom', 'shoes'].filter((s) => !bySlot[s].length && !(s !== 'shoes' && bySlot.dress.length));
  const broadBrief = buildFallbackBroadBriefs({ requireLayer: false, allowLayer: true })[0];
  for (const slot of Object.keys(bySlot)) {
    bySlot[slot].sort((a, b) => scorer.rankItem(b, broadBrief) - scorer.rankItem(a, broadBrief) || String(a.id).localeCompare(String(b.id)));
  }
  const requiredSet = new Set(requiredIds.map(String));
  const pinSlot = (slot) => {
    const pinned = bySlot[slot].filter((it) => requiredSet.has(String(it.id)));
    return pinned.length ? pinned : bySlot[slot].slice(0, 6);
  };
  const slotLists = {
    top: pinSlot('top'),
    outerwear: pinSlot('outerwear'),
    bottom: pinSlot('bottom'),
    shoes: pinSlot('shoes'),
    dress: pinSlot('dress'),
  };
  // Ordered slot templates for genuinely sparse closets (e.g. 0 shoes, 0 bottoms, or dress without shoes).
  const templates = [
    ['top', 'outerwear', 'bottom'],
    ['top', 'bottom'],
    ['dress', 'outerwear'],
    ['outerwear', 'bottom', 'shoes'],
    ['top', 'outerwear', 'shoes'],
    ['outerwear', 'bottom'],
    ['top', 'shoes'],
    ['bottom', 'shoes'],
    ['outerwear', 'shoes'],
    ['dress'],
  ];
  const looks = [];
  const seenSigs = new Set();
  for (const template of templates) {
    if (!template.every((s) => slotLists[s].length > 0)) continue;
    const combos = template.reduce(
      (acc, slot) => acc.flatMap((prefix) => slotLists[slot].slice(0, 4).map((item) => [...prefix, item])),
      [[]],
    );
    for (const items of combos) {
      if (requiredIds.some((id) => !items.some((it) => String(it.id) === String(id)))) continue;
      if (items.some((it, idx) => items.slice(0, idx).some((other) => sameProduct(it, other)))) continue;
      const sig = items.map((it) => String(it.id)).sort().join('|');
      if (seenSigs.has(sig)) continue;
      const gate = await hardGate(items, context);
      if (!gate || gate.ok !== true) continue;
      const quality = scorer.rankLook(items, broadBrief);
      if (!quality) continue;
      seenSigs.add(sig);
      looks.push({
        id: `s6_sparse_${looks.length + 1}_${sig.slice(0, 12)}`,
        briefId: broadBrief.id,
        brief: broadBrief,
        items,
        fashion: quality,
        seedScore: quality.score,
      });
      if (looks.length >= 24) break;
    }
    if (looks.length >= 24) break;
  }
  looks.sort((a, b) => (b.fashion?.score ?? 0) - (a.fashion?.score ?? 0) || String(a.id).localeCompare(String(b.id)));
  return { looks, missingSlots };
}

/**
 * One gentle step beyond the quiz choice, no extra onboarding questions.
 * Neighbor concepts are suggestions, never independent style overrides:
 * every SKU still passes the ORIGINAL requested style, occasion, dress code,
 * weather, and budget hard gates.
 */
export function adjacentCreativeStyles(style, dressCode) {
  if (dressCode === 'formal' || dressCode === 'athletic') return [];
  const neighbors = {
    old_money: ['semi_classic', 'minimalist'],
    classic: ['semi_classic', 'minimalist'],
    semi_classic: ['old_money', 'minimalist'],
    minimalist: ['semi_classic', 'casual'],
    casual: ['minimalist', 'semi_classic'],
    business_casual: ['minimalist', 'old_money'],
    smart_casual: ['semi_classic', 'minimalist'],
  };
  return neighbors[style] || [];
}

// The broad Ivy/preppy concept family is correct for weekends, but a Work
// intent needs office-weight garment roles *before* candidate retrieval.
// Otherwise seed retrieval overweights casual plaid/gingham shirts and heavy
// leisure footwear; a later NVIDIA veto has only four slots to fix them.
// This adjusts concept *preferences*, never budget, stock, anchors, or the
// visual quality gate. Every final SKU still passes the original hard gates.
const OLD_MONEY_OFFICE_ROLES = Object.freeze({
  'refined-ivy': [
    ['dress-shirt'], ['blazer', 'cardigan'], ['chino', 'tailored-trouser'], ['loafer', 'derby'],
  ],
  'textured-tailoring': [
    ['dress-shirt', 'fine-knit'], ['blazer', 'coat'], ['tailored-trouser', 'trouser'], ['derby', 'loafer', 'monk'],
  ],
  'smart-knit-layering': [
    ['dress-shirt', 'fine-knit'], ['cardigan'], ['tailored-trouser', 'chino'], ['loafer', 'chelsea'],
  ],
});
export function refineQuietOfficeConcept(concept, context) {
  // The source-bound catalog has genuine alternatives for an editorial
  // preference; wardrobe/mixed modes must never imply an owned SKU can be
  // substituted just because the office formula prefers another subtype.
  const style = String(context?.style || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  if (context?.sourceMode !== 'catalog' || style !== 'old_money' ||
      (!OFFICE_INTENT.test(String(context?.occasion || '')) &&
       !OFFICE_INTENT.test(String(context?.request || '')) &&
       !OFFICE_INTENT.test(String(context?.brief || ''))) ||
      !OLD_MONEY_OFFICE_ROLES[concept?.id]) return concept;
  const roles = OLD_MONEY_OFFICE_ROLES[concept.id];
  return { ...concept, slots: roles.map(slot => [...slot]) };
}

export function fashionStylingContext(request) {
  const weather = resolveStylistWeather(request.brief, request.weather);
  const context = stylingContext({ ...request, weather, request: request.brief, optionalLayer: request.optionalLayer === true });
  // The shared context treated an unqualified wedding as casual. Keep an
  // explicit beach/casual wedding or dress code distinct from that default.
  const dressCode = ['formal', 'smart', 'casual', 'athletic'].includes(request.dressCode) ? request.dressCode : null;
  const wedding = /\bwedding\b/i.test(context.occasion);
  const casualWedding = /\b(?:casual|beach)\b/i.test(`${context.occasion} ${context.request}`);
  if (dressCode) return { ...context, dressCode };
  return wedding && !casualWedding ? { ...context, dressCode: 'formal' } : context;
}

/** A polished catalog dinner at 12–17°C needs an intentional outer layer.
 * The weather policy already treats <18°C as cool, but the cloud's default
 * `optionalLayer:true` + the narrower `hasColdLayerIntent(<12)` let the
 * house concepts still nominate bare polo/trousers/boots at 13°C. Respect
 * an explicit request for no jacket and warmer/relaxed scenarios. This is
 * a structural shortlist policy, not fabricated weather or a visual verdict.
 */
export function polishedEveningLayerRequired(context) {
  if(context?.sourceMode!=='catalog')return false;
  const temperature=context.weather?.temp;
  if(!Number.isFinite(temperature)||temperature>=18)return false;
  const style=String(context.style||'').trim().toLowerCase().replace(/[\s-]+/g,'_');
  if(!['semi_classic','classic','old_money','business_casual'].includes(style))return false;
  if(!/\b(date|dinner|romantic|cocktail|evening)\b/i.test(String(context.occasion||'')))return false;
  const text=String(context.request||'');
  if(deliberatelyRelaxedIntent(text))return false;
  if(/\b(?:no|without|skip)\s+(?:(?:an?|any|extra|additional)\s+){0,3}(?:layers?|outerwear|jacket|blazer|coat|cardigan)\b/i.test(text) ||
    /без\s+(?:(?:лишнего|дополнительного)\s+)?(?:пиджака|куртки|пальто|кардигана|верхней\s+одежды|слоёв|слоя)/i.test(text))return false;
  return true;
}

/**
 * Present a diverse, provenance-safe cross-brief sample to the model-led
 * Fashion Director. The model sees ANONYMOUS tokens and attributes observed
 * in current source-hash-verified photos, not merchant names or raw IDs.
 */
export function directorSlatePreview(looks, aiPlans = [], { includePublicCatalogNames = false } = {}) {
  const canon=x=>String(x||'').trim().toLowerCase().replace(/[\s-]+/g,'_');
  const aiKeys=(Array.isArray(aiPlans)?aiPlans:[]).map(p=>canon(p.id));
  const groups=new Map();
  for(const look of Array.isArray(looks)?looks:[]){
    if(!Number.isFinite(look?.fashion?.score)||!Array.isArray(look.items))continue;
    const key=String(look.briefId||'unplanned');
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(look);
  }
  const keys=[...new Set([...aiKeys,...groups.keys()])].filter(k=>groups.has(k));
  const chosen=[],used=new Set();
  for(let round=0;round<9&&chosen.length<28;round++){
    for(const key of keys){
      const arr=groups.get(key)||[];
      const diverse=arr.find(look=>!used.has(look.id)&&chosen.every(prev=>
        overlaps(prev,look)<Math.min(prev.items.length,look.items.length)-1));
      const look=diverse||arr.find(x=>!used.has(x.id));
      if(!look)continue;
      chosen.push(look);used.add(look.id);
      if(chosen.length>=28)break;
    }
  }
  const attrs=['color','subtype','formality','texture','pattern','volume',
    'length','bulk','soleProfile','footwearPurpose','collar'];
  const opaqueProducts=new Map();
  return chosen.map((look,index)=>({
    token:'L'+String(index).padStart(2,'0'),
    direction:aiKeys.includes(String(look.briefId||''))?'ai':'house',
    qualityHint:look.fashion.score,
    items:look.items.map(item=>{
      const profile=currentVisual(item),photo={};
      for(const name of attrs){
        const o=profile?.attributes?.[name];
        if(confidentVisual(o)&&typeof o.value==='string')photo[name]=o.value;
      }
      // Anonymous per-request product identity lets the model recognize when
      // two complete outfits reuse the same item, without revealing its SKU.
      const key=baseProductId(String(item.id));
      if(!opaqueProducts.has(key))opaqueProducts.set(key,
        'P'+String(opaqueProducts.size).padStart(3,'0'));
      // Catalog-only public product labels convey purpose (resort, technical,
      // dress) that photo color/slot vectors cannot establish. Explicitly
      // opt-in only for sourceMode=catalog; no user-owned item names go out.
      const merchantLabel=includePublicCatalogNames && typeof item.name==='string'
        ? item.name.replace(/[<>{}\u0000-\u001f]/g,' ').trim().slice(0,64):'';
      return {slot:item.macroCategory,subtype:item.subtype,
        itemToken:opaqueProducts.get(key),photo,
        ...(merchantLabel?{merchantLabel}:{})};
    }),
    look,
  }));
}

function extractVisualAtelierOutfits(rawOutfits, preparedById) {
  if (!Array.isArray(rawOutfits) || !(preparedById instanceof Map)) {
    return { looks: [], metaByKey: new Map() };
  }
  const safeStr = (value, maxLen = 280) => (typeof value === 'string'
    ? value.replace(/https?:\/\/[^\s]+/gi, '').replace(/[\u0000-\u001f]/g, ' ').trim().slice(0, maxLen)
    : '');
  const entries = [];
  for (let idx = 0; idx < Math.min(8, rawOutfits.length); idx++) {
    const raw = rawOutfits[idx];
    if (!raw || typeof raw !== 'object') continue;
    const rawItems = Array.isArray(raw)
      ? raw
      : Array.isArray(raw.items)
        ? raw.items
        : slots.map((slot) => raw[slot]).filter(Boolean);
    if (!Array.isArray(rawItems) || rawItems.length < 3 || rawItems.length > 4) continue;
    const resolvedItems = [];
    let valid = true;
    const seenSlots = new Set();
    for (const candidate of rawItems) {
      const id = candidate && typeof candidate === 'object' ? String(candidate.id || '').trim() : '';
      const authentic = id ? preparedById.get(id) : null;
      if (!authentic || seenSlots.has(authentic.macroCategory)) {
        valid = false;
        break;
      }
      seenSlots.add(authentic.macroCategory);
      resolvedItems.push(authentic);
    }
    if (!valid || !['top', 'bottom', 'shoes'].every((slot) => seenSlots.has(slot))) continue;
    const dirIdx = Number.isInteger(raw.directionIndex) && raw.directionIndex >= 0 && raw.directionIndex < 3
      ? raw.directionIndex
      : idx;
    const meta = Array.isArray(raw)
      ? null
      : {
          directionIndex: dirIdx,
          title: safeStr(raw.title, 80),
          visualHarmonyRationale: safeStr(raw.visualHarmonyRationale, 240),
          stylingNote: safeStr(raw.stylingNote || raw.stylistNote, 320),
          whyItFlattersYou: safeStr(raw.whyItFlattersYou, 260),
          stylingTips: Array.isArray(raw.stylingTips)
            ? raw.stylingTips.map((tip) => safeStr(tip, 140)).filter(Boolean).slice(0, 4)
            : [],
        };
    entries.push({ dirIdx, order: idx, items: resolvedItems, meta });
  }
  entries.sort((a, b) => a.dirIdx - b.dirIdx || a.order - b.order);
  const metaByKey = new Map();
  const looks = entries.map((entry) => {
    const key = entry.items.map((item) => String(item.id)).sort().join('|');
    if (entry.meta && !metaByKey.has(key)) metaByKey.set(key, entry.meta);
    return entry.items;
  });
  return { looks, metaByKey };
}

export async function recommendFashionDeck({
  request, catalog, referenceBriefs = [], hardGate, priceToBudgetCurrency, visualCritic, canJudgeOutfit,
  // Optional trusted inventory-grounded AI directions; still subject to the
  // exact same retrieval, price, wardrobe, weather and visual checks.
  aiCreativeBriefs = [],
  // Server-only exact licensed-photo product IDs, source-hash+rights checked
  // against the CURRENT merchant catalog. Never a client styling control.
  photoFirstPriorityIds=null,
  // Server-only AI chooser of REAL outfit finalists (no invented SKU access).
  selectDirectorFinalists,
  // Optional prebuilt model from feedback_taste.mjs (explicit thumbs rows).
  // Absent/inert model = byte-identical legacy ranking (back-compat).
  feedbackTaste,
  // Passed by the trusted cloud handler only after validating the official
  // CBU snapshot; the app never provides these rates to the ranker.
  valueFxRates,
  // Cloud staging can opt into reviewing all three displayed looks in one
  // bounded provider batch. The isolated local / offline paths stay unchanged.
  visualDeckReview = false,
  // Trusted server-only inference budget: fewer provider calls improve cloud
  // latency and cost while each displayed look still requires its OWN full
  // photographic verdict. Local QA keeps the eight-call ceiling by default.
  visualCandidateLimit = MAX_VISUAL_CANDIDATES,
  // Optional in canary only: the third unreviewed merchant look must actually
  // load every product image, instead of displaying a 403/404/blank tile.
  canDisplayOutfit,
  // Only for isolated staging: after exactly two NVIDIA-approved looks,
  // permit ONE additional source-verified, independently styled finalist
  // that was NOT sent to NVIDIA. It is explicitly NOT_JUDGED in the response;
  // never reintroduce a model-vetoed or timed-out candidate, or invent evidence.
  allowUnreviewedVisualFill = false,
  // Server-owned REAL staging time left, never a client-provided budget.
  // A second paid photo wave is forbidden unless the Render compute still
  // has enough time to return a valid response (not a deadline 504).
  photoRescueRemainingMs = null,
  // Model-level whole-deck EDITORIAL decision after independent garment
  // photo approval. It cannot introduce unapproved merchandise. Any
  // cross-look selection still passes the unchanged selectVisualDeck gates.
  selectPhotoApprovedPortfolio = null,
  // Isolated STAGING-only: the AI creates novel COMPLETE outfits by choosing
  // actual approved SKU tokens, not by choosing the old ranker's prebuilt cards.
  selectCatalogCompositions = null,
  // A second photo-critic-informed CREATIVE SKU pass for insufficient
  // casual/date portfolios (isolated 72s staging only). The server is the
  // sole authority for this paid inference callback and remaining deadline.
  selectCatalogRescueCompositions = null,
  // Phase 3 Personal Style DNA, Unified Taste, Quality Flywheel, Per-Direction
  // Retrieval & Surgical 1-Slot Visual Refinement parameters:
  personalStyleDna = null,
  styleDnaPromptBlock = '',
  tasteProfile = null,
  qualityFlywheel = null,
  qualityMap = null,
  boardRenderer = null,
  photoByteCache = null,
  fastVisualMode = false,
  prewarmPhotos = null,
  fxSnapshot = null,
  perDirectionPools = null,
  // Visual-First Atelier Showroom Composition & Visual Swap Selection (V3):
  // Fail-closed by default (`visualAtelierAllowed = false`) so merchant photo
  // rights are NEVER violated silently in cloud staging/production. Only runs
  // when licensed `catalog_photo_cache_v1` (`photoFirstCatalogReady`) is ready
  // OR explicit dev/QA `allowLocalShowroomVisualComposition === true`.
  visualAtelierCompose = null,
  visualAtelierAllowed = false,
  visualAtelierConfigured = false,
  visualAtelierOptions = null,
  visualReplacementSelector = null,
  providerRouter = null,
}) {
  const reviewedLimit = Number.isInteger(visualCandidateLimit)
    ? Math.max(3,Math.min(MAX_VISUAL_CANDIDATES,visualCandidateLimit)) : MAX_VISUAL_CANDIDATES;
  const context = fashionStylingContext(request);
  const hasVisualAtelier = typeof visualAtelierCompose === 'function';
  const visualAtelierPermitted = visualAtelierAllowed === true;
  let visualAtelierStatus = (hasVisualAtelier || visualAtelierConfigured === true)
    ? (visualAtelierPermitted ? 'not_configured' : 'skipped_unlicensed')
    : 'not_configured';
  let visualAtelierDetails = null;
  const canRunVisualAtelier = hasVisualAtelier && visualAtelierPermitted &&
    context.sourceMode === 'catalog' &&
    visualDeckReview && typeof visualCritic === 'function' &&
    typeof canJudgeOutfit === 'function';
  const modelLed = context.sourceMode === 'catalog' &&
    visualDeckReview && typeof visualCritic === 'function' &&
    typeof canJudgeOutfit === 'function' && typeof selectDirectorFinalists === 'function';
  // The isolated 72-second catalog publisher requires four real SKUs. Never
  // pay a whole-look PHOTO verdict for three garments which the cloud release
  // boundary must discard. Compose a suitable REAL layer, not a fake fourth.
  const catalogFourItemIntent = (modelLed &&
    typeof selectCatalogCompositions === 'function') ||
    (canRunVisualAtelier && context.optionalLayer === false);
  const weather = context.weather;
  const reference = referenceBriefs.find(({ referenceId }) => referenceId === request.referenceId);
  const forceLayer = !context.optionalLayer || hasColdLayerIntent(weather) ||
    context.dressCode === 'formal' || polishedEveningLayerRequired(context);
  const composition = resolveOutfitComposition(context.style, weather, context.request, context.optionalLayer);
  const requiredIds = [...new Set([...(request.requiredIds || []), ...(context.anchorId ? [context.anchorId] : [])])];
  const hasLockedOuterwear = requiredIds.length > 0 && (Array.isArray(catalog) ? catalog : []).some(
    (item) => item && requiredIds.includes(String(item.id)) && String(item.macroCategory || '').toLowerCase() === 'outerwear',
  );
  const noLayer = !forceLayer && !hasLockedOuterwear && !composition.layered;
  const adaptLayer = (brief) => {
    if (hasLockedOuterwear) {
      return brief.roles.outerwear.length
        ? { ...brief, layerPolicy: 'required' }
        : { ...brief, roles: { ...brief.roles, outerwear: ['blazer', 'jacket', 'coat', 'cardigan', 'overshirt'] }, layerPolicy: 'required' };
    }
    if (noLayer) return { ...brief, layerPolicy: 'absent' };
    if (forceLayer && brief.roles.outerwear.length) return { ...brief, layerPolicy: 'required' };
    if (forceLayer) return null;
    return brief;
  };
  const house = outfitConcepts({ ...context, optionalLayer: noLayer })
    .map((concept) => refineQuietOfficeConcept(concept, context))
    .map((concept) => ({
    id: concept.id, name: concept.title, palette: [...concept.palette], silhouette: concept.silhouette,
    roles: Object.fromEntries(slots.map((slot, index) => [slot, [...(concept.slots[index] || [])].slice(0, 10)])),
    layerPolicy: concept.layerRole === 'absent' ? 'absent' : context.optionalLayer && !forceLayer ? 'optional' : 'required',
  }));
  const neighborHouse = adjacentCreativeStyles(context.style, context.dressCode)
    .flatMap((style) => outfitConcepts({ ...context, style, optionalLayer: noLayer })
      .slice(0, 1).map((concept) => ({
        id: `adjacent-${style}-${concept.id}`,
        name: concept.title,
        palette: [...concept.palette],
        silhouette: concept.silhouette,
        roles: Object.fromEntries(slots.map((slot,index) =>
          [slot,[...(concept.slots[index] || [])].slice(0,10)])),
        layerPolicy: concept.layerRole === 'absent' ? 'absent'
          : context.optionalLayer && !forceLayer ? 'optional' : 'required',
      })));
  const references = [reference, ...referenceBriefs.filter((brief) => brief !== reference)].filter(Boolean);
  // Let a bounded AI Creative Director design the FIRST three architectures,
  // while keeping the established house references as safe fallback choices.
  // These are *plans*, never invented items or guaranteed approved looks.
  // The retrieval kernel canonicalizes brief IDs (`ai-director-1` ->
  // `ai_director_1`). Compare canonical IDs or AI candidates become invisible.
  const canonicalBriefId = value => String(value || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  const aiPlans = Array.isArray(aiCreativeBriefs) ? aiCreativeBriefs.slice(0, 3).filter(
    brief => brief?.generatedBy === 's6-creative-director-v1' &&
      brief?.roles && slots.every(slot => Array.isArray(brief.roles[slot]))
  ) : [];
  const briefs = [...aiPlans, ...house, ...neighborHouse, ...references]
    .map(adaptLayer).filter(Boolean).slice(0, 10);
  if (!briefs.length) return { status: 'no_feasible_looks', outfits: [], diagnostics: { visualVerdict: 'NOT_RUN' } };
  const priceProfile = buildPriceProfile(catalog,valueFxRates);
  // Reuse this EXACT scorer for AI-selected new combinations. Its WeakMaps
  // contain the already prepared real catalog items from this retrieval,
  // and its structure/weather constraints cannot be overridden by the LLM.
  const fashionScorer=makeFashionScorer(context,reference,
    Array.isArray(request.recentSignatures)?request.recentSignatures.slice(-32):[],{
      priceProfile,budgeted:!!request.budget,
      layerOptional:context.optionalLayer===true&&!forceLayer,
      requiredIds,feedbackTaste,photoDirectorEnabled:modelLed,
      personalStyleDna,tasteProfile,
    });
  const resolvedQualityMap = qualityMap || (typeof qualityFlywheel?.getLookupMap === 'function' ? qualityFlywheel.getLookupMap() : null);
  let resolvedPerDirectionPools = perDirectionPools;
  // THE AI FASHION DESIGNER STARTS BEFORE THE LEGACY LOOK RANKER.
  // No finished formula-look is a prerequisite for an independent designer
  // to select real, photographed garments. Ranker retrieval runs concurrently
  // solely as a source-safe fallback and to populate the proven hard gate
  // scorer. The early AI's returned SKU selections are NEVER displayed until
  // the same independent full-look hard gate and NVIDIA PHOTO judge approve.
  let parallelComposition=null;
  let sourceVerifiedAiFirst=[];
  const runAiFirstComposition = request.sourceMode==='catalog'&&!requiredIds.length&&
    ((modelLed&&typeof selectCatalogCompositions==='function')||canRunVisualAtelier);
  if(runAiFirstComposition){
    const excludedBases=new Set(
      (Array.isArray(request.excludedIds)?request.excludedIds:[])
        .map(id=>baseProductId(String(id))));
    // Keep balanced per-slot representation when large catalogs (>650 items)
    // arrive grouped by slot so affordable shoes and warm layers are never truncated.
    const composerWindow=(Array.isArray(catalog)&&catalog.length>650)?(()=>{
      const bySlot=Object.fromEntries(slots.map(s=>[s,[]]));
      const other=[];
      for(const it of catalog){
        if(!it||excludedBases.has(baseProductId(String(it.id))))continue;
        if(bySlot[it.macroCategory])bySlot[it.macroCategory].push(it);
        else other.push(it);
      }
      const out=[];
      const maxPerSlot=170;
      for(let i=0;i<maxPerSlot&&out.length<650;i++){
        let added=false;
        for(const s of slots){
          if(i<bySlot[s].length&&out.length<650){out.push(bySlot[s][i]);added=true;}
        }
        if(!added)break;
      }
      for(const it of other){if(out.length>=650)break;out.push(it);}
      return out;
    })():(Array.isArray(catalog)?catalog.slice(0,650):[]);
    const prepared=composerWindow
      .filter(item=>!excludedBases.has(baseProductId(String(item.id))))
      .map(item=>fashionScorer.prepare(item)).filter(Boolean);
    // When the first visual artist is legally enabled, ensure that even
    // source-authorized items OUTSIDE the 650-item ranker window reach the
    // actual artist's limited 48-P-token menu. All original SKU feasibility
    // checks and catalogue product identities remain unchanged.
    const pictured=photoFirstPriorityIds instanceof Set&&Array.isArray(catalog)
      ?catalog.filter(item=>photoFirstPriorityIds.has(String(item.id))&&
        !excludedBases.has(baseProductId(String(item.id))))
        .map(item=>fashionScorer.prepare(item)).filter(Boolean):[];
    const visualSeed=pictured.length
      ?[...new Map([...pictured,...prepared].map(x=>
        [baseProductId(String(x.id)),x])).values()].slice(0,650)
      :prepared;
    const pool=sourceBoundCompositionPool([],{
      additionalItems:visualSeed,inventoryFirst:true,
      explorationSlots:4,directions:aiPlans,feedbackTaste,
      photoFirstPriorityIds,
    });
    if(!resolvedPerDirectionPools&&visualSeed.length){
      try{
        resolvedPerDirectionPools=buildPerDirectionCandidatePools({
          directions:aiPlans,catalog:visualSeed,
          context:{...context,budget:request.budget,requiredIds,hygieneAlreadyApplied:true,priceToBudgetCurrency,...(fxSnapshot?{fxSnapshot}:{})},
          priceToBudgetCurrency,
          ...(fxSnapshot?{fxSnapshot}:{}),
          personalStyleDna,tasteProfile,qualityMap:resolvedQualityMap,perSlotLimit:14,
        });
      }catch{resolvedPerDirectionPools=null;}
    }
    const effectivePoolForCount = Array.isArray(resolvedPerDirectionPools?.unifiedPool) &&
      resolvedPerDirectionPools.unifiedPool.length >= 12
      ? resolvedPerDirectionPools.unifiedPool
      : pool;
    const counts=Object.fromEntries(slots.map(slot=>
      [slot,effectivePoolForCount.filter(p=>p.slot===slot).length]));
    const minSlotCount = Array.isArray(resolvedPerDirectionPools?.unifiedPool) &&
      resolvedPerDirectionPools.unifiedPool.length >= 12 ? 3 : 6;
    const enough=['top','bottom','shoes',...(forceLayer?['outerwear']:[])]
      .every(slot=>counts[slot]>=minSlotCount);
    const contextPrompt={
      style:context.style,occasion:context.occasion,brief:context.request,
      weatherCelsius:Number.isFinite(context.weather?.temp)?context.weather.temp:null,
      preferences:context.preferences,
      ...(personalStyleDna?.presentation?{presentation:personalStyleDna.presentation}:{}),
    };
    // VISUAL-FIRST SHOWROOM COMPOSITION (V3):
    // Runs ONLY when `visualAtelierAllowed === true` (licensed photo cache ready
    // in cloud OR explicit local Simulator dev/QA opt-in). Every visually composed
    // outfit MUST still pass the immutable source, budget, physical, 4-item, and
    // independent full-photo critic gates.
    if(canRunVisualAtelier){
      const preparedById=new Map(visualSeed.map(item=>[String(item.id),item]));
      const atelierSlotsReady=['top','bottom','shoes',...(forceLayer||catalogFourItemIntent?['outerwear']:[])]
        .every(slot=>visualSeed.some(item=>item.macroCategory===slot));
      if(atelierSlotsReady){
        let atelierResult=null;
        try{
          atelierResult=await Promise.resolve(visualAtelierCompose({
            directions:aiPlans,
            perDirectionPools:resolvedPerDirectionPools,
            catalog:visualSeed,
            context:{...contextPrompt,budget:request.budget,weather:context.weather,sourceMode:request.sourceMode,language:context.language},
            personalStyleDna,
            styleDnaPromptBlock,
            ...(typeof tasteProfile?.promptSummary==='string'&&tasteProfile.promptSummary
              ?{tastePromptBlock:tasteProfile.promptSummary}:{}),
            ...(typeof priceToBudgetCurrency==='function'?{priceToBudgetCurrency}:{}),
            ...(Array.isArray(request.excludedIds)&&request.excludedIds.length
              ?{excludedIds:request.excludedIds}:{}),
            ...(photoByteCache?{photoCache:photoByteCache}:{}),
            ...(providerRouter?{providerRouter}:{}),
            minValidOutfits:2,
            repairDuplicateTokens:true,
            ...(visualAtelierOptions&&typeof visualAtelierOptions==='object'?visualAtelierOptions:{}),
          }));
        }catch{
          atelierResult={status:'fallback',outfits:[]};
        }
        const rawOutfits=Array.isArray(atelierResult?.outfits)?atelierResult.outfits:[];
        const {looks:extractedLooks,metaByKey}=extractVisualAtelierOutfits(rawOutfits,preparedById);
        const atelierAdmitted=[];
        if(atelierResult?.status==='applied'&&extractedLooks.length>0){
          const verified=await sourceVerifyComposedOutfits({
            looks:extractedLooks,request:{...request,requiredIds},requiredIds,
            hardGate,priceToBudgetCurrency,scorer:fashionScorer,
            sourceMode:request.sourceMode,creativePlans:aiPlans,
          });
          const palette=context.preferences;
          for(const look of verified){
            if((catalogFourItemIntent||context.optionalLayer===false)&&!eligibleCatalogFourItemPhotoCandidate(look))continue;
            if(verifiedAvoidColors(palette?.avoidColors).length&&
              photographicPaletteEvidence(look,palette,requiredIds).blocked)continue;
            try{
              if(await canJudgeOutfit(look,reference?.referenceId??null)===true){
                const metaKey=look.items.map(it=>String(it.id)).sort().join('|');
                const visualAtelierMeta=metaByKey.get(metaKey)||null;
                atelierAdmitted.push(visualAtelierMeta?{...look,visualAtelierMeta}:look);
              }
            }catch{}
          }
        }
        if(atelierAdmitted.length>=2){
          visualAtelierStatus='applied';
          sourceVerifiedAiFirst.push(...atelierAdmitted);
          // Instantly top up Wave-1 backup candidates from per-direction pools (<2ms, 0 network calls)
          // so Visual Critique has 5-6 disjoint 4-item candidates (with the Visual Atelier looks first)
          // without triggering the 22s synchronous legacy retrieval or 16s secondary LLM composer.
          if(sourceVerifiedAiFirst.length<6){
            const usedBases=new Set(
              sourceVerifiedAiFirst.flatMap(l=>(l.items||[]).map(it=>baseProductId(String(it.id)))),
            );
            const rawBackupCombos=[];
            const dirBuckets=Array.isArray(resolvedPerDirectionPools?.directions)
              ?resolvedPerDirectionPools.directions:[];
            const showroomItemIds=new Set(
              atelierResult?.showroomBoard?.tokens
                ?Object.values(atelierResult.showroomBoard.tokens).map(e=>String(e?.item?.id||'')).filter(Boolean)
                :[],
            );
            const slotSource=(dirIdx,slot)=>{
              const fromDir=Array.isArray(dirBuckets[dirIdx]?.slots?.[slot])
                ?dirBuckets[dirIdx].slots[slot].map(e=>e?.item||e).filter(Boolean):[];
              const fromDirShowroom=fromDir.filter(it=>showroomItemIds.has(String(it?.id||'')));
              const fromDirRest=fromDir.filter(it=>!showroomItemIds.has(String(it?.id||'')));
              const fromPool=effectivePoolForCount.filter(e=>e?.slot===slot).map(e=>e?.item).filter(Boolean);
              return [...fromDirShowroom,...fromDirRest,...fromPool];
            };
            const backupSceneText=`${request?.occasion||''} ${request?.style||''}`;
            const backupElevated=/\b(?:work|office|business|formal|date|dinner|old[_ -]?money|classic)\b/i.test(backupSceneText);
            const backupBlackTie=/\b(?:black[- ]?tie|gala|tuxedo|opera|white[- ]?tie)\b/i.test(`${backupSceneText} ${request?.brief||''}`);
            const backupItemAllowed=(it,slot)=>{
              const titleLower=String(it?.name||'').toLowerCase();
              const subLower=String(it?.subtype||'').toLowerCase();
              if(!backupBlackTie&&/\b(?:tuxedo|dinner\s+jackets?|smoking\s+jackets?|satin\s+shawl|silk\s+shawl|black[- ]?tie)\b/i.test(titleLower))return false;
              if(backupElevated){
                if(/\b(?:sweatshirts?|hoodies?|joggers?|sweat\s*pants?|track\s*pants?|tracksuits?|fleece\s*pants?|lounge\s*pants?|varsity|collegiate|graphic\s+t(?:ee|-?shirt)?|ck\s+logo|logo\s+sweat|monogram\s+sweat)\b/i.test(titleLower))return false;
                if(['athletic-trouser','sweatshirt','hoodie','shorts','sport-sneaker'].includes(subLower))return false;
                if(slot==='bottom'&&/\b(?:drawstring|elastic(?:ated)?\s+waist|fleece|lounge)\b/i.test(titleLower)&&!/\b(?:tailored|suit|pleated|dress\s+trouser|wool\s+trouser)\b/i.test(titleLower))return false;
              }
              return true;
            };
            for(let bIdx=0;bIdx<4&&rawBackupCombos.length<4;bIdx++){
              const dirIdx=bIdx%Math.max(1,dirBuckets.length||3);
              const combo=[];
              const localBases=new Set();
              for(const slot of ['top','outerwear','bottom','shoes']){
                const candidate=slotSource(dirIdx,slot).find(it=>{
                  const key=baseProductId(String(it?.id||''));
                  if(!key||usedBases.has(key)||localBases.has(key))return false;
                  if(!backupItemAllowed(it,slot))return false;
                  if(request?.budget&&typeof priceToBudgetCurrency==='function'){
                    const conv=priceToBudgetCurrency(it,request.budget.currency,request);
                    if(!Number.isFinite(conv)||conv<=0||conv>request.budget.amount*0.42)return false;
                  }
                  return true;
                });
                if(candidate){
                  combo.push(candidate);
                  localBases.add(baseProductId(String(candidate.id)));
                }
              }
              if(combo.length===4){
                for(const k of localBases)usedBases.add(k);
                rawBackupCombos.push(combo);
              }
            }
            if(rawBackupCombos.length>0){
              const backupVerified=await sourceVerifyComposedOutfits({
                looks:rawBackupCombos,request:{...request,requiredIds},requiredIds,
                hardGate,priceToBudgetCurrency,scorer:fashionScorer,
                sourceMode:request.sourceMode,creativePlans:aiPlans,
              });
              const palette=context.preferences;
              for(const look of backupVerified){
                if(sourceVerifiedAiFirst.length>=6)break;
                if(sourceVerifiedAiFirst.some(existing=>existing.id===look.id))continue;
                if((catalogFourItemIntent||context.optionalLayer===false)&&!eligibleCatalogFourItemPhotoCandidate(look))continue;
                if(verifiedAvoidColors(palette?.avoidColors).length&&
                  photographicPaletteEvidence(look,palette,requiredIds).blocked)continue;
                try{
                  if(await canJudgeOutfit(look,reference?.referenceId??null)===true){
                    sourceVerifiedAiFirst.push(look);
                  }
                }catch{}
              }
            }
          }
        }else{
          visualAtelierStatus='fallback';
        }
        visualAtelierDetails={
          status:visualAtelierStatus,
          proposed:rawOutfits.length,
          admitted:atelierAdmitted.length,
          provider:typeof atelierResult?.provider==='string'?atelierResult.provider.slice(0,32):null,
          model:typeof atelierResult?.model==='string'?atelierResult.model.slice(0,80):null,
          latencyMs:Number.isFinite(atelierResult?.latencyMs)?Math.round(atelierResult.latencyMs):null,
        };
      }else{
        visualAtelierStatus='fallback';
        visualAtelierDetails={status:'fallback',proposed:0,admitted:0,reason:'insufficient_inventory'};
      }
    }
    if(sourceVerifiedAiFirst.length>=3&&visualAtelierStatus==='applied'){
      parallelComposition={
        pool,
        fromVisualAtelier:true,
        visualAtelierAdmitted:[...sourceVerifiedAiFirst],
        promise:Promise.resolve({
          status:'composed',
          looks:sourceVerifiedAiFirst.map(l=>l.items),
          providerCalls:1,
          visualMenuStatus:'applied',
          providerFamily:'visual_atelier',
        }),
      };
    }else if(enough&&modelLed&&typeof selectCatalogCompositions==='function'){
      // Invoke the bounded provider request synchronously: its first await
      // yields while the ranker computes. Never leave a dangling rejection.
      let promise;
      try{
        // Start provider I/O NOW, before any retrieval kernel execution.
        promise=Promise.resolve(selectCatalogCompositions({
          pool,perDirectionPools:resolvedPerDirectionPools,
          personalStyleDna,styleDnaPromptBlock,tasteProfile,
          directions:aiPlans,outfitCount:6,feedbackTaste,context:contextPrompt,
          layerRequired:forceLayer||catalogFourItemIntent,
             allowLayer:!noLayer||catalogFourItemIntent,parallel:true,
        })).catch(()=>({status:'provider_unavailable',looks:[],providerCalls:1}));
      }catch{
        promise=Promise.resolve({status:'provider_unavailable',
          looks:[],providerCalls:1});
      }
      // IMPORTANT: the legacy retrieval is CPU-heavy and synchronous for
      // ~20-26s in LIVE Render requests. Letting it run while awaiting a
      // network AI promise blocks the Node event loop; an otherwise-fast
      // NVIDIA answer is incorrectly timed out before callbacks can run.
      // AI is the PRIMARY designer. Await its independently submitted
      // source-bound outfit design FIRST, before any legacy CPU work.
      const initial=await promise;
      if(initial?.status==='composed'&&Array.isArray(initial.looks)){
        const admitted=await sourceVerifyComposedOutfits({
          looks:initial.looks,request:{...request,requiredIds},requiredIds,
          hardGate,priceToBudgetCurrency,scorer:fashionScorer,
          sourceMode:request.sourceMode,creativePlans:aiPlans,
        });
        // Source/budget/physical admission, original item identities and
        // transmission permission are all mandatory. This is NOT photo
        // approval. Every surviving whole look still goes through NVIDIA.
        const palette=context.preferences;
        for(const look of admitted){
          if(sourceVerifiedAiFirst.some(existing=>existing.id===look.id))continue;
          if(catalogFourItemIntent && !eligibleCatalogFourItemPhotoCandidate(look))continue;
          if(verifiedAvoidColors(palette?.avoidColors).length&&
            photographicPaletteEvidence(look,palette,requiredIds).blocked)continue;
          try{
            if(await canJudgeOutfit(look,reference?.referenceId??null)===true)
              sourceVerifiedAiFirst.push(look);
          }catch{}
        }
      }
      if(visualAtelierStatus==='applied'&&sourceVerifiedAiFirst.length>=2){
        parallelComposition={
          pool,
          fromVisualAtelier:true,
          visualAtelierAdmitted:[...sourceVerifiedAiFirst],
          promise:Promise.resolve(initial),
        };
      }else{
        parallelComposition={pool,promise:Promise.resolve(initial)};
      }
    }else if(visualAtelierStatus==='applied'&&sourceVerifiedAiFirst.length>=2){
      parallelComposition={
        pool,
        fromVisualAtelier:true,
        visualAtelierAdmitted:[...sourceVerifiedAiFirst],
        promise:Promise.resolve({
          status:'composed',
          looks:sourceVerifiedAiFirst.map(l=>l.items),
          providerCalls:1,
          visualMenuStatus:'applied',
          providerFamily:'visual_atelier',
        }),
      };
    }
  }
  const aiFirstFastTrack=sourceVerifiedAiFirst.length>=3;
  // The proven legacy retrieval is only a FALLBACK if the independent AI
  // did not construct at least three complete, source-admitted looks.
  // It must never slow a successful AI fashion design or consume the CPU
  // while the model's network request is still in flight.
  let retrieval=aiFirstFastTrack
    ?{shortlist:sourceVerifiedAiFirst,diagnostics:{
      retrievalMode:'source_verified_ai_first',
      candidateCount:sourceVerifiedAiFirst.length,
      exclusions:{requested:0},
    }}
    :await shortlistRetrievalDeck({
      request: { ...request, requiredIds }, catalog, hardGate, priceToBudgetCurrency,
      creativeDirector: async () => briefs,
      options: { fashion: fashionScorer,
        perRole: verifiedAvoidColors(context.preferences?.avoidColors).length?12:8,
        perBrief: 100, maxVisual: 72 },
    });
  // A single cross-slot veto applies to selection AND visual challengers.
  // The pre-reviewed critic must never fill a rejected outfit from another
  // path after an NVIDIA verdict. Retain exact SKU and feasibility admission.
  const editorialVetoes = {};
  // The new photo-backed AI path owns taste and occasion/editorial choices,
  // rather than accumulating product-title regexes. Keep the hard physical
  // weather gate, and restore ALL legacy fashion gates if AI abstains.
  let selectable = retrieval.shortlist.filter((look) => {
    const reason = editorialRegisterVeto(look, context);
    if (!reason || (modelLed && reason !== 'cool_weather_sleeveless_single_layer')) return true;
    editorialVetoes[reason] = (editorialVetoes[reason] || 0) + 1;
    return false;
  });
  let fallbackTier = 0;
  const relaxedConstraints = [];
  let sparseWardrobePartialSlots = false;
  let missingWardrobeSlots = [];
  let visualQualityFallback = false;
  let fallbackReason = null;

  // PROGRESSIVE BEST-POSSIBLE-MATCH FALLBACK LADDER:
  // Tier 0 (strict fashion rules above) runs FIRST with zero change when good
  // outfits exist. Only when Tier 0 yields 0 selectable looks do we step down
  // progressively while strictly preserving real SKUs, source-mode ownership,
  // hardGate, explicit budgets (never inventing FX), and pinned anchors.
  if (selectable.length === 0) {
    const catalogHasAdmittedOuterwear = (Array.isArray(catalog) ? catalog : []).some((item) => {
      if (!item || String(item.macroCategory || '').toLowerCase() !== 'outerwear') return false;
      if (request.sourceMode === 'catalog' && item.isShopItem !== true) return false;
      if (request.sourceMode === 'wardrobe' && item.isShopItem === true) return false;
      return typeof (item.imageUrl || item.image_url) === 'string' && String(item.imageUrl || item.image_url).startsWith('https://');
    });
    // Preserve cold-weather outerwear when outerwear genuinely exists and an
    // explicit budget was the only blocker (never drop a winter coat to beat a budget).
    const keepColdLayerForBudget = Boolean(
      request.budget &&
      hasColdLayerIntent(weather) &&
      catalogHasAdmittedOuterwear &&
      (retrieval.diagnostics?.rejections?.budget || 0) > 0,
    );
    const keepLayerRequired = hasLockedOuterwear || keepColdLayerForBudget;
    // In 75s catalog mode (`optionalLayer: false`) with admitted outerwear,
    // prefer full 4-item ensembles FIRST across fallback tiers before relaxing
    // to 3-item looks so enforceCatalogFourItemDeck preserves 3 full 4-item cards.
    const preferCatalogFourItem = Boolean(
      request.sourceMode === 'catalog' &&
      context.optionalLayer === false &&
      catalogHasAdmittedOuterwear &&
      !keepLayerRequired,
    );

    // Tier 1: Relax recency exclusions, required-layer rigidity (unless locked
    // outerwear or cold+budget), and editorial register veto.
    const runTier1 = async (requireLayer) => {
      const t1Briefs = briefs.map((b) => ({
        ...b,
        layerPolicy: requireLayer ? 'required' : (b.roles.outerwear.length ? 'optional' : 'absent'),
      }));
      return shortlistRetrievalDeck({
        request: { ...request, requiredIds, excludedIds: [] },
        catalog,
        hardGate,
        priceToBudgetCurrency,
        creativeDirector: async () => t1Briefs,
        options: {
          fashion: fashionScorer,
          perRole: 16,
          perBrief: 100,
          maxVisual: 72,
          allowDressCompositions: true,
        },
      });
    };
    let tier1Retrieval = preferCatalogFourItem ? await runTier1(true) : null;
    if (!tier1Retrieval || tier1Retrieval.shortlist.length < 3) {
      const relaxedTier1 = await runTier1(keepLayerRequired);
      if (!tier1Retrieval || relaxedTier1.shortlist.length > tier1Retrieval.shortlist.length) {
        tier1Retrieval = relaxedTier1;
      }
    }
    if (tier1Retrieval.shortlist.length > 0) {
      retrieval = tier1Retrieval;
      selectable = tier1Retrieval.shortlist;
      fallbackTier = 1;
      fallbackReason = 'strict_pool_empty_relaxed_exclusions_and_layer';
      relaxedConstraints.push('recency_exclusions', 'editorial_register_veto');
      if (!keepLayerRequired && !selectable.every((l) => l.items.length === 4)) {
        relaxedConstraints.push('layer_policy');
      }
    }

    const wardrobePromotedTopOnly = request.sourceMode === 'wardrobe' &&
      !(Array.isArray(catalog) ? catalog : []).some((it) => it && ['top', 'dress'].includes(String(it.macroCategory || '').toLowerCase()));
    const relaxedRequireLayer = wardrobePromotedTopOnly ? false : keepLayerRequired;

    // Tier 2: Relax soft style/occasion/climate/preference item gates (converting
    // mismatches into scoring penalties so closest real matches still rank first),
    // and broaden role briefs so unusual garment subtypes still assemble around anchors.
    if (selectable.length === 0 && !keepColdLayerForBudget) {
      const runTier2 = async (requireLayer) => {
        const tier2Scorer = makeFashionScorer(
          context,
          reference,
          Array.isArray(request.recentSignatures) ? request.recentSignatures.slice(-32) : [],
          {
            priceProfile,
            budgeted: !!request.budget,
            layerOptional: !requireLayer,
            requiredIds,
            feedbackTaste,
            photoDirectorEnabled: false,
            personalStyleDna,
            tasteProfile,
            relaxedLevel: 1,
          },
        );
        const tier2Catalog = request.sourceMode === 'wardrobe'
          ? augmentSparseWardrobeTopsFromOuterwear(catalog)
          : catalog;
        const tier2Briefs = buildFallbackBroadBriefs({
          requireLayer,
          allowLayer: true,
        });
        return shortlistRetrievalDeck({
          request: { ...request, requiredIds, excludedIds: [] },
          catalog: tier2Catalog,
          hardGate,
          priceToBudgetCurrency,
          creativeDirector: async () => tier2Briefs,
          options: {
            fashion: tier2Scorer,
            perRole: 18,
            perBrief: 100,
            maxVisual: 72,
            allowDressCompositions: true,
          },
        });
      };
      let tier2Retrieval = preferCatalogFourItem ? await runTier2(true) : null;
      if (!tier2Retrieval || tier2Retrieval.shortlist.length < 3) {
        const relaxedTier2 = await runTier2(relaxedRequireLayer);
        if (!tier2Retrieval || relaxedTier2.shortlist.length > tier2Retrieval.shortlist.length) {
          tier2Retrieval = relaxedTier2;
        }
      }
      if (tier2Retrieval.shortlist.length > 0) {
        retrieval = tier2Retrieval;
        selectable = tier2Retrieval.shortlist;
        fallbackTier = 2;
        fallbackReason = requiredIds.length > 0 ? 'anchor_best_possible_match' : 'soft_constraints_best_possible_match';
        relaxedConstraints.push('recency_exclusions', 'editorial_register_veto', 'layer_policy', 'style_occasion_gates', 'climate_gates', 'preference_gates', 'soft_coherence');
      }
    }

    // Tier 3: Best-possible coherence rescue (including critical weather conflict
    // around an explicit anchor or single-season wardrobe), plus sparse-wardrobe
    // partial-slot rescue ONLY when a closet physically lacks a mandatory slot.
    if (selectable.length === 0 && !keepColdLayerForBudget) {
      const runTier3 = async (requireLayer) => {
        const tier3Scorer = makeFashionScorer(
          context,
          reference,
          Array.isArray(request.recentSignatures) ? request.recentSignatures.slice(-32) : [],
          {
            priceProfile,
            budgeted: !!request.budget,
            layerOptional: !requireLayer,
            requiredIds,
            feedbackTaste,
            photoDirectorEnabled: false,
            personalStyleDna,
            tasteProfile,
            relaxedLevel: 2,
          },
        );
        const tier3Catalog = request.sourceMode === 'wardrobe'
          ? augmentSparseWardrobeTopsFromOuterwear(catalog)
          : catalog;
        const tier3Briefs = buildFallbackBroadBriefs({
          requireLayer,
          allowLayer: true,
        });
        return shortlistRetrievalDeck({
          request: { ...request, requiredIds, excludedIds: [] },
          catalog: tier3Catalog,
          hardGate,
          priceToBudgetCurrency,
          creativeDirector: async () => tier3Briefs,
          options: {
            fashion: tier3Scorer,
            perRole: 20,
            perBrief: 100,
            maxVisual: 72,
            allowDressCompositions: true,
          },
        });
      };
      let tier3Retrieval = preferCatalogFourItem ? await runTier3(true) : null;
      if (!tier3Retrieval || tier3Retrieval.shortlist.length < 3) {
        const relaxedTier3 = await runTier3(relaxedRequireLayer);
        if (!tier3Retrieval || relaxedTier3.shortlist.length > tier3Retrieval.shortlist.length) {
          tier3Retrieval = relaxedTier3;
        }
      }
      if (tier3Retrieval.shortlist.length > 0) {
        retrieval = tier3Retrieval;
        selectable = tier3Retrieval.shortlist;
        fallbackTier = 3;
        fallbackReason = requiredIds.length > 0 ? 'anchor_coherence_rescue' : 'coherence_best_possible_match';
        relaxedConstraints.push('recency_exclusions', 'editorial_register_veto', 'layer_policy', 'style_occasion_gates', 'climate_gates', 'preference_gates', 'coherence_soft_rescue');
      } else if (request.sourceMode === 'wardrobe' && !request.budget) {
        const sparseScorer = makeFashionScorer(
          context,
          reference,
          Array.isArray(request.recentSignatures) ? request.recentSignatures.slice(-32) : [],
          {
            priceProfile,
            budgeted: false,
            layerOptional: true,
            requiredIds,
            feedbackTaste,
            photoDirectorEnabled: false,
            personalStyleDna,
            tasteProfile,
            relaxedLevel: 2,
            allowSparsePartialSlots: true,
          },
        );
        const sparse = await buildSparseWardrobePartialSlotLooks({
          catalog,
          context,
          requiredIds,
          hardGate,
          scorer: sparseScorer,
        });
        if (sparse.looks.length > 0) {
          selectable = sparse.looks;
          retrieval = {
            ...retrieval,
            shortlist: sparse.looks,
            diagnostics: {
              ...(retrieval.diagnostics || {}),
              candidateCount: sparse.looks.length,
              shortlisted: sparse.looks.length,
            },
          };
          fallbackTier = 3;
          sparseWardrobePartialSlots = true;
          missingWardrobeSlots = sparse.missingSlots;
          fallbackReason = 'sparse_wardrobe_partial_slots';
          relaxedConstraints.push('sparse_wardrobe_missing_slots');
        }
      }
    }
  }
  const deckContext = { ...context, requiredIds };
  rerankFashionCandidates(selectable, deckContext);
  const layerMix = { three: 0, four: 0 };
  for (const candidate of selectable) layerMix[candidate.items.length === 3 ? 'three' : 'four'] += 1;
  const ordered = selectable.map((c) => c.fashion?.score).filter(Number.isFinite).sort((a, b) => b - a);
  let selected = chooseDeck(selectable, deckContext);
  const floor = fallbackTier > 0
    ? { kept: selected, limited: false }
    : applyExclusionQualityFloor(
        selected, ordered[0] ?? NaN, (retrieval.diagnostics.exclusions?.requested || 0) > 0);
  selected = floor.kept;
  if ((fallbackTier > 0 || requiredIds.length > 0) && selected.length < 3 && selectable.length > selected.length) {
    selected = topUpBestMatchDeck(selected, selectable, { target: 3 });
  }
  let visualVerdict = 'NOT_RUN', visualWinner;
  const visualEvidenceById = new Map();
  const visualReferenceModeById = new Map();
  let visualReviewCoverage = null;
  let visualQualityDecisions = null;
  let modelFashionSelection = {status:'not_enabled',candidatesSeen:0,chosen:0};
  let composerPool=null;
  let primaryCritiques=[];
  let secondaryCritiques=[];
  // Reference-optional review: a deck with no matching reference brief is
  // still visually judged on its product images alone (the critic marks such
  // verdicts referenceless and never claims a reference comparison). With a
  // reference, behavior is unchanged.
  const permitted = async (look) => {
    if(catalogFourItemIntent && !eligibleCatalogFourItemPhotoCandidate(look))return false;
    try { return await canJudgeOutfit(look, reference?.referenceId ?? null) === true; } catch { return false; }
  };
  if (visualDeckReview && (selected.length || modelLed) && typeof visualCritic === 'function' &&
      typeof canJudgeOutfit === 'function') {
    // Budgeted and source-verified finalist pool. Expand beyond the three
    // displayed directions: one timed-out NVIDIA call and one real fashion
    // rejection must not force a two-look deck when better alternatives exist.
    // The critic still owns every approval and enforces an eight-call paid cap.
    const candidates = [];
    // Under explicit color exclusions the deterministic top-3 may carry
    // UNKNOWN PHOTO COLORS: old code paid NVIDIA for all three, only to veto
    // them as grey/navy. Prefer image-grounded safe candidates BEFORE paid
    // vision. Unknown is not a known bad product, it can still be a fallback
    // if there is insufficient verified merchandise.
    const explicitColorPreferences=context.sourceMode==='catalog' &&
      verifiedAvoidColors(context.preferences?.avoidColors).length>0;
    let modelChosen=false;
    const skuCompositionReceipt={
      status:'not_run',proposed:0,admitted:0,previewProducts:0,
      exploratoryProducts:0,parallel:!!parallelComposition,
      visualMenuStatus:'not_run',aiFirst:!!parallelComposition,
      retrievalSkipped:aiFirstFastTrack,
    };
    if(modelLed){
      const reviewable=[];
      for(const look of selectable)if(await permitted(look))reviewable.push(look);
      const preview=directorSlatePreview(reviewable,aiPlans,{
        includePublicCatalogNames:request.sourceMode==='catalog',
      });
      modelFashionSelection={status:'insufficient_candidates',candidatesSeen:preview.length,chosen:0};
      // PRIMARY AI composition path: the model is given 12 different real
      // merchandise pieces per role, and CREATES six independent candidate
      // ensembles for the same eight-photo critic budget. This gives AI
      // fashion decisions priority over ranker-built filler; the separate
      // photo editor still displays no more than three proven looks.
      // Previously it merely selected ranker-prebuilt L cards and rejected
      // 7/8 in real Classic/Work because the combinations were already bad.
      // Every new combination is rerun through the REAL source/budget/weather
      // hard gate, the existing scorer and the independent NVIDIA photo judge.
      // If the composer abstains, the existing model-led selector is retained.
      if(typeof selectCatalogCompositions==='function'&&
          request.sourceMode==='catalog'&&!requiredIds.length&&
          (reviewable.length>=6||parallelComposition!==null)){
        // Context/owner admissions are enforced by the SAME retrieval
        // preparer before exposing any additional real SKU to the composer.
        // The old prebuilt-look shortlist remains a quality seed, NOT a
        // restriction to one dozen nearly identical office shirts.
        let pool=parallelComposition?.pool;
        if(!pool){
          const excludedBases=new Set(
            (Array.isArray(request.excludedIds)?request.excludedIds:[])
              .map(id=>baseProductId(String(id))));
          const extra=Array.isArray(catalog)?catalog.slice(0,650)
            .filter(item=>!excludedBases.has(baseProductId(String(item.id))))
            .map(item=>fashionScorer.prepare(item)).filter(Boolean):[];
          pool=sourceBoundCompositionPool(reviewable,{
            additionalItems:extra,explorationSlots:4,directions:aiPlans,feedbackTaste,
          });
          if(!resolvedPerDirectionPools&&extra.length){
            try{
              resolvedPerDirectionPools=buildPerDirectionCandidatePools({
                directions:aiPlans,catalog:extra,
                context:{...context,budget:request.budget,requiredIds,hygieneAlreadyApplied:true,priceToBudgetCurrency,...(fxSnapshot?{fxSnapshot}:{})},
                priceToBudgetCurrency,
                ...(fxSnapshot?{fxSnapshot}:{}),
                personalStyleDna,tasteProfile,qualityMap:resolvedQualityMap,perSlotLimit:14,
              });
            }catch{resolvedPerDirectionPools=null;}
          }
        }
        composerPool=pool;
        skuCompositionReceipt.previewProducts=pool.length;
        skuCompositionReceipt.designDirections=aiPlans.length;
        skuCompositionReceipt.exploratoryProducts=pool.filter(p=>
          !reviewable.some(look=>look.items.some(item=>item.id===p.item.id))).length;
        try{
          if(parallelComposition?.fromVisualAtelier&&Array.isArray(parallelComposition.visualAtelierAdmitted)){
            skuCompositionReceipt.status='composed';
            skuCompositionReceipt.studio='not_run';
            skuCompositionReceipt.visualMenuStatus='applied';
            skuCompositionReceipt.proposed=visualAtelierDetails?.proposed??parallelComposition.visualAtelierAdmitted.length;
            modelFashionSelection={
              status:'composed',
              candidatesSeen:pool.length,
              chosen:0,
              providerCalls:1,
              compositionMode:true,
              ...(visualAtelierDetails?{visualAtelier:visualAtelierDetails}:{}),
            };
            for(const look of parallelComposition.visualAtelierAdmitted){
              if(explicitColorPreferences&&
                photographicPaletteEvidence(look,context.preferences,requiredIds).blocked)continue;
              if(await permitted(look))candidates.push(look);
            }
            skuCompositionReceipt.admitted=candidates.length;
            modelFashionSelection.chosen=candidates.length;
            modelChosen=candidates.length>=2;
            if(!modelChosen)candidates.length=0;
          }else{
          const composition=parallelComposition
            ?await parallelComposition.promise
            :await selectCatalogCompositions({
              pool,perDirectionPools:resolvedPerDirectionPools,
              personalStyleDna,styleDnaPromptBlock,tasteProfile,
              directions:aiPlans,outfitCount:6,feedbackTaste,context:{
                style:context.style,occasion:context.occasion,brief:context.request,
                weatherCelsius:Number.isFinite(context.weather?.temp)?context.weather.temp:null,
                preferences:context.preferences,
                ...(personalStyleDna?.presentation?{presentation:personalStyleDna.presentation}:{}),
              },layerRequired:forceLayer||catalogFourItemIntent,
             allowLayer:!noLayer||catalogFourItemIntent,
            });
          skuCompositionReceipt.status=String(composition?.status||'unavailable').slice(0,40);
          skuCompositionReceipt.studio=
            ['nemotron','cross_lab_kimi','nemotron_fallback',
              'nemotron_plus_kimi_initial','cross_lab_kimi_initial_fallback',
              'nemotron_plus_kimi_parallel','nemotron_parallel',
              'cross_lab_kimi_parallel']
              .includes(composition?.providerFamily)
              ?composition.providerFamily:'not_run';
          skuCompositionReceipt.visualMenuStatus=
            typeof composition?.visualMenuStatus==='string'
              ?composition.visualMenuStatus.slice(0,40):'not_run';
          skuCompositionReceipt.proposed=Array.isArray(composition?.looks)
            ?composition.looks.length:0;
          modelFashionSelection={
            status:String(composition?.status||'unavailable').slice(0,40),
            candidatesSeen:pool.length,
            chosen:0,
            providerCalls:Math.min(2,Math.max(0,Number(composition?.providerCalls)||0)),
            compositionMode:true,
            ...(visualAtelierDetails?{visualAtelier:visualAtelierDetails}:{}),
          };
          if(composition?.status==='composed'&&Array.isArray(composition.looks)){
            const admitted=await sourceVerifyComposedOutfits({
              looks:composition.looks,
              request:{...request,requiredIds},requiredIds,
              hardGate,priceToBudgetCurrency,scorer:fashionScorer,
              sourceMode:request.sourceMode,creativePlans:aiPlans,
            });
            for(const look of admitted){
              if(explicitColorPreferences&&
                photographicPaletteEvidence(look,context.preferences,requiredIds).blocked)continue;
              if(await permitted(look))candidates.push(look);
            }
            skuCompositionReceipt.admitted=candidates.length;
            modelFashionSelection.chosen=candidates.length;
            // One surviving composition isn't enough to ignore existing
            // director's six alternatives. Fall back to ordinary choices.
            modelChosen=candidates.length>=2;
            if(!modelChosen)candidates.length=0;
            else modelFashionSelection.status='composed';
          }
          }
        }catch{
          skuCompositionReceipt.status='composition_unavailable';
          modelFashionSelection={status:'composition_unavailable',
            candidatesSeen:pool.length,chosen:0,compositionMode:true};
        }
      }
      if(!modelChosen&&preview.length>=6){
        try{
          const decision=await selectDirectorFinalists({
            options:preview.map(({look,...safe})=>safe),
            context:{
              style:context.style,occasion:context.occasion,brief:context.request,
              weatherCelsius:Number.isFinite(context.weather?.temp)?context.weather.temp:null,
              preferences:context.preferences,
            },
          });
          modelFashionSelection={
            status:String(decision?.status||'no_decision').slice(0,40),
            candidatesSeen:preview.length,chosen:0,
            providerCalls:Math.min(1,Math.max(0,Number(decision?.providerCalls)||0)),
            ...(Number.isFinite(decision?.timeLeftMs)?
              {timeLeftMs:Math.round(decision.timeLeftMs)}:{}),
            ...(Number.isFinite(decision?.timeoutMs)?
              {timeoutMs:Math.round(decision.timeoutMs)}:{}),
          };
          if(decision?.status==='selected'&&Array.isArray(decision.tokens)){
            const byToken=new Map(preview.map(x=>[x.token,x.look]));
            for(const token of decision.tokens.slice(0,6)){
              const look=byToken.get(token);
              if(!look||candidates.some(x=>x.id===look.id))continue;
              if(explicitColorPreferences&&
                photographicPaletteEvidence(look,context.preferences,requiredIds).blocked)continue;
              if(await permitted(look))candidates.push(look);
            }
            modelChosen=candidates.length>=3;
            modelFashionSelection.chosen=candidates.length;
            if(modelChosen){
              const original=[...candidates];
              const metrics=creativeMetrics(deckContext);
              const portfolio=assembleIndependentVisualPortfolio(
                reviewable,original,requiredIds,metrics,reviewedLimit);
              const core=portfolio.slice(0,3);
              modelFashionSelection.uniqueTripleBefore=
                visualProductUniqueTripleCount(original,requiredIds)>0;
              modelFashionSelection.uniqueTripleAvailable=
                core.length===3&&visualProductUniqueTripleCount(core,requiredIds)>0;
              if(modelFashionSelection.uniqueTripleAvailable){
                candidates.splice(0,candidates.length,...portfolio);
                modelFashionSelection.coreModelChoices=
                  core.filter(x=>original.some(y=>y.id===x.id)).length;
                modelFashionSelection.portfolioSize=candidates.length;
                modelFashionSelection.portfolioTriples=
                  visualProductUniqueTripleCount(candidates,requiredIds);
                modelFashionSelection.portfolioSingleVetoResilience=
                  visualPortfolioSingleVetoResilience(candidates,requiredIds);
              } else if(context.dressCode==='formal'&&request.sourceMode==='catalog'){
                // A strict formal dress code can force identical four ROLE
                // names even when two genuine suit palettes are visually
                // different. Photograph product-independent complete outfits
                // and let NVIDIA verify their real jacket/trouser color shifts
                // before calling them separate tailored directions.
                const probe=assembleFormalPhotoProbePortfolio(
                  reviewable,original,requiredIds,reviewedLimit);
                if(probe.length>=3){
                  candidates.splice(0,candidates.length,...probe);
                  modelFashionSelection.formalPhotoProbe=true;
                  modelFashionSelection.portfolioSize=candidates.length;
                  modelFashionSelection.coreModelChoices=
                    probe.slice(0,3).filter(x=>original.some(y=>y.id===x.id)).length;
                }
              }
            }
          }
        }catch{
          modelFashionSelection={status:'selection_unavailable',
            candidatesSeen:preview.length,chosen:0};
        }
      }
      if(!modelChosen){
        // A timed-out AI may have admitted garments that older title-only
        // filters excluded. Reconstruct a complete legacy fashion scorer over
        // the real pre-approved shortlist before choosing any fallback. Never
        // wipe out every valid candidate if strict legacy re-filtering empties it.
        const preRecoverySelectable = selectable;
        const preRecoverySelected = selected;
        candidates.length=0;
        const recoveryScorer=makeFashionScorer(context,reference,
          Array.isArray(request.recentSignatures)?request.recentSignatures.slice(-32):[],{
            priceProfile,budgeted:!!request.budget,
            layerOptional:context.optionalLayer===true&&!forceLayer,
            requiredIds,feedbackTaste,
            photoDirectorEnabled:false,
          });
        const recoveredSelectable=selectable.flatMap(look=>{
          const prepared=look.items.map(item=>recoveryScorer.prepare(item));
          if(prepared.some(x=>!x))return [];
          const quality=recoveryScorer.rankLook(prepared,look.brief);
          if(!quality)return [];
          return [{...look,items:prepared,fashion:quality,seedScore:quality.score}];
        }).filter(look=>!editorialRegisterVeto(look,context));
        if (recoveredSelectable.length > 0) {
          selectable = recoveredSelectable;
          rerankFashionCandidates(selectable,deckContext);
          selected = chooseDeck(selectable,deckContext);
        } else if (preRecoverySelectable.length > 0) {
          selectable = preRecoverySelectable;
          selected = preRecoverySelected.length > 0
            ? preRecoverySelected
            : topUpBestMatchDeck([], preRecoverySelectable, { target: 3 });
          if (fallbackTier === 0) fallbackTier = 1;
          fallbackReason = fallbackReason || 'legacy_recovery_preserved_candidates';
          relaxedConstraints.push('legacy_recovery_strict_gate');
        }
        if(modelFashionSelection.status==='selected')
          modelFashionSelection.status='insufficient_admitted_selection';
      }
    }
    if(modelLed)modelFashionSelection.skuCompositionReceipt=skuCompositionReceipt;
    if(!modelLed&&visualAtelierStatus==='applied'&&sourceVerifiedAiFirst.length>=2){
      for(const look of sourceVerifiedAiFirst){
        if(candidates.some(other=>other.id===look.id))continue;
        if(explicitColorPreferences&&
          photographicPaletteEvidence(look,context.preferences,requiredIds).blocked)continue;
        if(await permitted(look))candidates.push(look);
      }
      if(candidates.length>=2){
        modelChosen=true;
        modelFashionSelection={
          status:'composed',
          candidatesSeen:sourceVerifiedAiFirst.length,
          chosen:candidates.length,
          providerCalls:1,
          compositionMode:true,
          ...(visualAtelierDetails?{visualAtelier:visualAtelierDetails}:{}),
        };
      }
    }
    if(!modelChosen)for(const look of selected) {
      if (explicitColorPreferences) {
        const evidence=photographicPaletteEvidence(look,context.preferences,requiredIds);
        if (!sufficientPhotographicPaletteEvidence(evidence)) continue;
      }
      if (await permitted(look)) candidates.push(look);
    }
    const metrics = creativeMetrics(deckContext);
    const leadScore = selected[0]?.fashion?.score ?? -Infinity;
    // Strongly photographed, PERSONALIZED catalog alternatives are reserved
    // before weakly evidenced lookalikes can exhaust 8 paid NVIDIA calls.
    // Only complete photos whose color intelligence matches the CURRENT
    // image+source hash count as verified. The provider still decides which
    // of these candidates actually looks good and matches the occasion.
    const photoSafe=explicitColorPreferences ? selectable
      .filter(look=>!candidates.some(other=>other.id===look.id) &&
        Number.isFinite(look.fashion?.score) &&
        look.fashion.score>=leadScore-VISUAL_CHALLENGER_QUALITY_WINDOW)
      .map(look=>({look,evidence:photographicPaletteEvidence(look,context.preferences,requiredIds)}))
      .filter(({evidence})=>sufficientPhotographicPaletteEvidence(evidence))
      .sort((a,b)=>b.evidence.score-a.evidence.score ||
        (b.look.fashion?.score??0)-(a.look.fashion?.score??0)) : [];
    let photoReserved=0;
    // The AI commissions THREE independent source-backed designs, never just
    // two. Keep PHOTO-review capacity for every actually available plan;
    // the original reviewer may STILL reject any or all of those choices.
    // This allocates scarce review ATTENTION, not artificial approval.
    const plannedReserve=Math.max(2,Math.min(3,aiPlans.length));
    const photoSafeReserve=Math.min(5,Math.max(0,
      reviewedLimit-candidates.length-plannedReserve));
    // Prefer SKUs not already present anywhere in the model-review batch.
    // Only on the second pass accept a materially different shared-cardigan
    // alternative as a last resort: it can still be useful if the original
    // candidate is vetoed. The displayed deck remains PRODUCT-unique.
    for(let pass=0;pass<2&&photoReserved<photoSafeReserve;pass++)for(const {look} of photoSafe){
      if(photoReserved>=photoSafeReserve || candidates.length>=reviewedLimit)break;
      if(candidates.some(other=>other.id===look.id))continue;
      if(candidates.some(other=>Math.max(other.items.length,look.items.length)-overlaps(other,look)<2))continue;
      if(pass===0 && candidates.some(other=>overlaps(other,look)>0 ||
        !independentOutfitDirection(look,other,requiredIds)))continue;
      if(await permitted(look)){candidates.push(look);photoReserved++;}
    }

    // A Creative Director is not useful if its inventory-grounded designs
    // are never shown to the visual critic. Reserve at most one challenge per
    // accepted AI plan BEFORE ordinary lookalike challengers consume the
    // eight-call NVIDIA limit. All candidates have passed exact SKU, hard
    // budget/occasion/retail admission and must also pass photo permission.
    // The AI choices enter critique, NOT the displayed deck. Only the
    // independent visual gate decides whether a lower-ranked but novel plan
    // deserves to displace a familiar safe house combination.
    const aiBriefIds = new Set(aiPlans.map(plan => canonicalBriefId(plan.id)));
    for (const plan of aiPlans) {
      if (candidates.length >= reviewedLimit) break;
      const planned = selectable.filter(look =>
        look.briefId === canonicalBriefId(plan.id) && !candidates.some(other => other.id === look.id) &&
        Number.isFinite(look.fashion?.score) &&
        (!explicitColorPreferences || !photographicPaletteEvidence(look,context.preferences,requiredIds).blocked))
        .sort((a,b) =>
          // AI plans have multiple actual SKU executions. Prefer the one
          // that adds genuinely NEW products instead of using the same
          // popular cardigan the first two outfits already contain.
          candidates.reduce((n,chosen)=>n+overlaps(chosen,a),0) -
          candidates.reduce((n,chosen)=>n+overlaps(chosen,b),0) ||
          (explicitColorPreferences ?
            photographicPaletteEvidence(b,context.preferences,requiredIds).score -
            photographicPaletteEvidence(a,context.preferences,requiredIds).score : 0) ||
          b.fashion.score - a.fashion.score);
      for (const look of planned.slice(0, 6)) {
        if (await permitted(look)) { candidates.push(look); break; }
      }
    }

    // Recompute marginal direction gain after EVERY alternate. The previous
    // one-time four-candidate sort could fill its only spare slot with a
    // redundant outfit, while all genuinely distinct challengers were hidden.
    while (candidates.length < reviewedLimit) {
      const current = candidates.length ? candidates : selected;
      const capacity = visualArchitectureCapacity(current, requiredIds);
      const rescueTriples = visualRescueTripleCount(current, requiredIds);
      const uniqueTriples=visualProductUniqueTripleCount(current,requiredIds);
      const pinned = new Set(requiredIds.map(String));
      const existingLayerArchetypes=new Set(current.map(look =>
        outerwearArchetype(look,requiredIds)).filter(Boolean));
      const usedTopIds = new Set(current.flatMap(({ items }) => (items || [])
        .filter(it => it.macroCategory === 'top' && !pinned.has(String(it.id)))
        .map(it => String(it.id))));
      const extras = rankVisualChallengerPool(selectable
        .filter(look => !candidates.some(chosen => chosen.id === look.id) &&
          Number.isFinite(look.fashion?.score) &&
          (!explicitColorPreferences ||
            !photographicPaletteEvidence(look,context.preferences,requiredIds).blocked) &&
          look.fashion.score >= leadScore - VISUAL_CHALLENGER_QUALITY_WINDOW &&
          // A challenger only needs to be materially different from SOME
          // existing direction. Near substitutes can replace a visually
          // rejected garment; the selector still requires final pairwise
          // independence, and the reviewer never approves an unjudged card.
          current.some(other => Math.max(other.items.length, look.items.length) - overlaps(other, look) >= 2))
        .map(look => ({
          look,
          capacityGain: visualArchitectureCapacity([...current, look], requiredIds) - capacity,
          rescueGain: visualRescueTripleCount([...current, look], requiredIds) - rescueTriples,
          uniqueTripleGain: visualProductUniqueTripleCount([...current,look],requiredIds) - uniqueTriples,
          outerwearGain: existingLayerArchetypes.size &&
            outerwearArchetype(look,requiredIds) &&
            !existingLayerArchetypes.has(outerwearArchetype(look,requiredIds)) ? 1 : 0,
          unseenTop: look.items.some(it => it.macroCategory === 'top' &&
            !pinned.has(String(it.id)) && !usedTopIds.has(String(it.id))) ? 1 : 0,
          difference: Math.min(...current.map(other =>
            directionDifference(other, look, metrics.featuresOf, metrics.featureDistance).distance)),
        }))
      );
      let alternate = null;
      for (const contender of extras) {
        if (await permitted(contender)) { alternate = contender; break; }
      }
      if (!alternate) break;
      candidates.push(alternate);
    }
    if (candidates.length) {
      primaryCritiques=[];
      const reviewOptions={
        target:Math.min(3,candidates.length), minNovelty:0.12, requiredIds,
          requireDistinctArchitectures: true,
          // Server-owned FORMAL-only alternative: the critic must positively
          // identify different blazer AND shirt/trouser photos. No other occasion
          // gets a softer architecture rule, and all photo quality floors stay.
          allowFormalPhotoPaletteDirections: context.dressCode==='formal'&&
            request.sourceMode==='catalog',
          requireNoProductReuse: request.sourceMode==='catalog',
          // Whole-outfit quality is conjunctive: correct colors cannot excuse
          // an unsuitable dress code or occasion. These are per-axis NVIDIA
          // verdict scores, never inferred user attributes or SKU heuristics.
          // A SECOND arbitrary stricter score floor on AI-selected looks
          // defeated the Fashion Director: NVIDIA could give an elegant
          // outfit 0.78 style, 0.75 occasion and 0.76 formality (all with a
          // positive whole-look verdict), yet the model-led path alone
          // vetoed it over a 0.02 margin. Keep one calibrated quality gate
          // for every mode, plus the photographic judge's explicit reject.
          minStyleFit: 0.72,
          minOccasionFit: 0.75,
          minFormalityFit: 0.70,
          avoidColors: context.preferences?.avoidColors || [],
          // Among already model-approved sets, a true signature/refresh/
          // discovery triple may outrank a near-tie with an "alternative"
          // third. This changes the chosen garments, not merely card labels,
          // without weakening any NVIDIA or editorial qualification gate.
          directionDeckBonus: (looks) => {
            if(looks.length!==3)return 0;
            const directions=labelCreativeDirections(looks,creativeMetrics(deckContext));
            return directions.every((direction)=>direction.qualified) ? 0.12 : 0;
          },
          preferValue: request.sourceMode === 'catalog' && !request.budget &&
            !requiredIds.length && !explicitlyRequestsLuxury(context),
          onCritiques:rows=>{primaryCritiques=rows;},
      };
      // Pre-fetch candidate photos in parallel into photoByteCache and pre-render
      // 1024x1024 proportion-aware studio look boards in parallel before Wave 1 critique.
      const waveBoardCache = new Map();
      const boundBoardRenderer = typeof boardRenderer === 'function'
        ? (items, opts = {}) => boardRenderer(items, {
            ...(photoByteCache ? { photoCache: photoByteCache } : {}),
            ...opts,
          })
        : null;
      const prepareVisualWave = async (waveCandidates) => {
        if (!Array.isArray(waveCandidates) || !waveCandidates.length) return;
        if (typeof prewarmPhotos === 'function') {
          try { await prewarmPhotos(waveCandidates); } catch { /* non-fatal warmup */ }
        }
        if (boundBoardRenderer && (fastVisualMode || waveCandidates.some((c) => c?.editorialBoardJpeg))) {
          await Promise.all(waveCandidates.map(async (cand) => {
            if (!cand?.id) return;
            if (cand.editorialBoardJpeg) {
              waveBoardCache.set(cand.id, cand.editorialBoardJpeg);
              return;
            }
            if (waveBoardCache.has(cand.id)) return;
            try {
              const rendered = await Promise.resolve(boundBoardRenderer(cand.items, {
                lookToken: cand.id,
                title: cand.brief?.name || 'STUDIO LOOK BOARD',
                anonymizeLabels: true,
                requireAllPhotos: true,
                deadlineMs: 4500,
              }));
              if (Buffer.isBuffer(rendered) || (rendered?.ok !== false && Buffer.isBuffer(rendered?.jpegBuffer || rendered?.bytes))) {
                waveBoardCache.set(cand.id, rendered);
              }
            } catch {
              // Fall back safely to verified individual slot photos
            }
          }));
        }
      };
      const waveAwareVisualCritic = async (payload, critiqueReq, criticOpts) => {
        const enrichedPayload = waveBoardCache.size > 0
          ? payload.map((item) => {
              const b = item.editorialBoardJpeg || waveBoardCache.get(item.id);
              return b ? { ...item, editorialBoardJpeg: b } : item;
            })
          : payload;
        const shouldEnrichReq = Boolean(fastVisualMode || waveBoardCache.size > 0 || styleDnaPromptBlock);
        const enrichedReq = shouldEnrichReq
          ? {
              ...critiqueReq,
              ...(Number.isFinite(context?.weather?.temp) ? { weather: context.weather } : {}),
              ...(styleDnaPromptBlock ? { personalStyleDnaPromptBlock: styleDnaPromptBlock } : {}),
            }
          : critiqueReq;
        const enrichedOpts = waveBoardCache.size > 0
          ? { ...(criticOpts || {}), editorialBoards: waveBoardCache }
          : criticOpts;
        return visualCritic(enrichedPayload, enrichedReq, enrichedOpts);
      };
      await prepareVisualWave(candidates);
      let reviewed=await evaluateVisualShortlist(
        {...retrieval,shortlist:candidates},request,waveAwareVisualCritic,reviewOptions);
      let rescueAttempted=0;
      secondaryCritiques=[];
      const recordCritiquesToFlywheel = async (critiqueRows, candidateList, decisionsList) => {
        if (!qualityFlywheel || !Array.isArray(critiqueRows) || !critiqueRows.length) return;
        const decisionById = new Map((decisionsList || []).map((d) => [d.candidateId, d]));
        for (const c of critiqueRows) {
          const lookObj = (candidateList || []).find((l) => l?.id === c?.candidateId);
          if (!lookObj || !Array.isArray(lookObj.items)) continue;
          const dec = decisionById.get(c.candidateId);
          const isApproved = dec ? dec.reason === 'approved' : (c.reject !== true && (c.confidence ?? 0) >= 0.6);
          try {
            if (typeof qualityFlywheel.recordOutcome === 'function') {
              await qualityFlywheel.recordOutcome({
                items: lookObj.items,
                approved: isApproved,
                weakestSlot: c.weakestSlot || null,
                defectCategory: c.defectCategory || (dec && dec.reason !== 'approved' ? dec.reason : null),
                editorialScore: c.editorialScore ?? null,
              });
            } else {
              await recordVisualCriticOutcome(qualityFlywheel, {
                items: lookObj.items,
                approved: isApproved,
                weakestSlot: c.weakestSlot || null,
                defectCategory: c.defectCategory || (dec && dec.reason !== 'approved' ? dec.reason : null),
                editorialScore: c.editorialScore ?? null,
              });
            }
          } catch {
            // Non-fatal telemetry/flywheel update
          }
        }
      };
      await recordCritiquesToFlywheel(
        primaryCritiques,
        candidates,
        reviewed.diagnostics?.visualQualityDecisions,
      );
      // TRUE HOT-PATH PARALLEL SURGICAL 1-SLOT RESCUE & POLISH:
      // Trigger when:
      //   (a) fewer than 3 architecturally distinct SKU-disjoint looks passed, OR
      //   (b) any selected look has editorialScore < 7.5 with an actionable weakestSlot.
      // Lock the 3 strong items, swap ONLY weakestSlot from the full hygienic
      // budget/climate-feasible catalog pool, re-render 1024x1024 studio boards
      // from cached bytes (~50ms), and verify visually IN PARALLEL (~2s)!
      const critiqueByCandidate = new Map(primaryCritiques.map((c) => [c.candidateId, c]));
      const selectedLookIds = new Set(reviewed.outfits.map((o) => o.id));
      const actionableWeakestSlot = (crit) =>
        Boolean(crit && ['top', 'outerwear', 'bottom', 'shoes'].includes(String(crit.weakestSlot || '').toLowerCase()));
      const polishCandidates = reviewed.outfits
        .map((o) => candidates.find((c) => c.id === o.id))
        .filter((c) => {
          if (!c) return false;
          const crit = critiqueByCandidate.get(c.id);
          return actionableWeakestSlot(crit)
            && typeof crit.editorialScore === 'number'
            && Number.isFinite(crit.editorialScore)
            && crit.editorialScore < 7.5;
        });
      const needsRescueCount = Math.max(0, 3 - reviewed.outfits.length);
      const selectedOriginalsPre = reviewed.outfits
        .map((o) => candidates.find((c) => c.id === o.id))
        .filter(Boolean);
      const pinnedSetPre = new Set(requiredIds.map(String));
      const collidingSlotsFor = (cand) => {
        if (!cand || !Array.isArray(cand.items)) return [];
        const cols = [];
        for (const it of cand.items) {
          if (!it || pinnedSetPre.has(String(it.id))) continue;
          const slotName = String(it.macroCategory || '').toLowerCase();
          if (!['top', 'outerwear', 'bottom', 'shoes'].includes(slotName)) continue;
          const collides = selectedOriginalsPre.some((peer) =>
            (peer.items || []).some((other) => !pinnedSetPre.has(String(other.id)) && sameProduct(it, other)),
          );
          if (collides) cols.push(slotName);
        }
        return cols;
      };
      const firstApprovedSet = new Set(
        (reviewed.diagnostics?.visualQualityDecisions || [])
          .filter((row) => row.reason === 'approved')
          .map((row) => row.candidateId),
      );
      const hasRescuableCollision = fastVisualMode && needsRescueCount > 0 && candidates.some((c) => {
        if (selectedLookIds.has(c.id) || !firstApprovedSet.has(c.id)) return false;
        const cols = collidingSlotsFor(c);
        return cols.length === 1;
      });
      if (
        (needsRescueCount > 0 || polishCandidates.length > 0) &&
        Array.isArray(primaryCritiques) &&
        (primaryCritiques.some(actionableWeakestSlot) || hasRescuableCollision) &&
        (typeof photoRescueRemainingMs !== 'function' || photoRescueRemainingMs() >= 4000)
      ) {
        const approvedNow = candidates.filter((x) => firstApprovedSet.has(x.id));
        const selectedOriginals = selectedOriginalsPre;
        const selectedUsedProductIds = new Set([
          ...(Array.isArray(request.excludedIds) ? request.excludedIds.map(String) : []),
          ...selectedOriginals.flatMap((x) => (x.items || []).map((it) => String(it.id))),
        ]);

        const rescueTargets = needsRescueCount > 0
          ? candidates.filter((c) => {
              if (selectedLookIds.has(c.id)) return false;
              const cols = collidingSlotsFor(c);
              if (cols.length > 1) return false; // 2+ SKU collisions cannot be fixed by a single 1-slot swap
              if (fastVisualMode && firstApprovedSet.has(c.id) && cols.length === 1) return true; // Approved look with 1 SKU collision
              const crit = critiqueByCandidate.get(c.id);
              return actionableWeakestSlot(crit);
            }).sort((a, b) => {
              const colsA = collidingSlotsFor(a);
              const colsB = collidingSlotsFor(b);
              const approvedColA = (firstApprovedSet.has(a.id) && colsA.length === 1) ? 1 : 0;
              const approvedColB = (firstApprovedSet.has(b.id) && colsB.length === 1) ? 1 : 0;
              // Prioritize ALREADY photo-approved looks with exactly 1 SKU collision — swapping that
              // single colliding slot yields a verified, 100% SKU-disjoint 3rd look with highest fidelity!
              if (approvedColB !== approvedColA) return approvedColB - approvedColA;
              const critA = critiqueByCandidate.get(a.id);
              const critB = critiqueByCandidate.get(b.id);
              const photoFixA = critA?.defectCategory === 'photo_quality_defect' ? 1 : 0;
              const photoFixB = critB?.defectCategory === 'photo_quality_defect' ? 1 : 0;
              if (photoFixB !== photoFixA) return photoFixB - photoFixA;
              const scoreA = Number.isFinite(critA?.editorialScore) ? critA.editorialScore : 0;
              const scoreB = Number.isFinite(critB?.editorialScore) ? critB.editorialScore : 0;
              return scoreB - scoreA;
            }).slice(0, Math.min(3, needsRescueCount + 1))
          : [];

        const polishTargets = polishCandidates
          .filter((c) => !rescueTargets.some((r) => r.id === c.id))
          .slice(0, Math.max(0, 3 - rescueTargets.length));

        const allSurgicalSpecs = [
          ...rescueTargets.map((look) => ({ look, mode: 'rescue' })),
          ...polishTargets.map((look) => ({ look, mode: 'polish' })),
        ];

        if (allSurgicalSpecs.length > 0) {
          const preparedSurgicalCatalog = Array.isArray(catalog)
            ? catalog.map((item) => fashionScorer.prepare(item)).filter(Boolean)
            : [];
          const allowedMs = typeof photoRescueRemainingMs === 'function'
            ? Math.max(1200, Math.min(15000, Math.floor(photoRescueRemainingMs() - 2000)))
            : 15000;
          const pinnedSet = pinnedSetPre;

          const parallelTargets = allSurgicalSpecs.map(({ look: targetLook, mode }) => {
            const rawCritique = critiqueByCandidate.get(targetLook.id);
            const colliding = mode === 'rescue' ? collidingSlotsFor(targetLook) : [];
            const targetCritique = colliding.length === 1
              ? {
                  ...(rawCritique || { approved: true, editorialScore: 7.4 }),
                  weakestSlot: colliding[0],
                  defectCategory: 'sku_collision',
                  repairDirective: `Replace duplicate ${colliding[0]} SKU with a harmonious unused catalog ${colliding[0]} so all 3 looks are 100% SKU-disjoint.`,
                }
              : rawCritique;
            const peerSelected = mode === 'polish'
              ? selectedOriginals.filter((s) => s.id !== targetLook.id)
              : selectedOriginals;
            return {
              look: targetLook,
              critique: targetCritique,
              lockedSlots: requiredIds
                .map((rid) => targetLook.items.find((it) => String(it.id) === String(rid))?.macroCategory)
                .filter(Boolean),
              context: { ...context, budget: request.budget, requiredIds },
              hardGateValidator: async (candidateItems, candidateLookObj) => {
                if (catalogFourItemIntent && !eligibleCatalogFourItemPhotoCandidate(candidateLookObj)) {
                  return { ok: false, reason: 'catalog_four_item_contract' };
                }
                if (typeof hardGate === 'function') {
                  const g = await hardGate(candidateItems);
                  if (g === false || (g && typeof g === 'object' && g.ok === false)) {
                    return { ok: false, reason: g?.reason || 'hard_gate_failed' };
                  }
                }
                if (request.budget && typeof priceToBudgetCurrency === 'function') {
                  let total = 0;
                  for (const it of candidateItems) {
                    if (it?.isShopItem !== false) {
                      const conv = priceToBudgetCurrency(it, request.budget.currency);
                      if (!Number.isFinite(conv)) return { ok: false, reason: 'currency_unconvertible' };
                      total += conv;
                    }
                  }
                  if (total > request.budget.amount) return { ok: false, reason: 'over_budget' };
                }
                if (request.sourceMode === 'catalog') {
                  const sharesWithPeer = peerSelected.some((peer) =>
                    candidateItems.some((it) => !pinnedSet.has(String(it.id))
                      && (peer.items || []).some((other) => !pinnedSet.has(String(other.id)) && sameProduct(it, other))),
                  );
                  if (sharesWithPeer) return { ok: false, reason: 'duplicate_sku_in_deck' };
                }
                if (context.dressCode !== 'formal' && peerSelected.length > 0) {
                  const distinctFromPeers = peerSelected.every((peer) =>
                    independentOutfitDirection(candidateLookObj, peer, requiredIds),
                  );
                  if (!distinctFromPeers) return { ok: false, reason: 'non_distinct_architecture' };
                }
                const ranked = fashionScorer.rankLook(candidateItems, targetLook.brief);
                if (!ranked) return { ok: false, reason: 'incoherent_look' };
                if (!(await permitted(candidateLookObj))) return { ok: false, reason: 'photo_unpermitted' };
                return { ok: true };
              },
            };
          });

          const refinedResults = await refineLooksSurgicallyInParallel({
            targets: parallelTargets,
            catalogPool: preparedSurgicalCatalog,
            context: { ...context, budget: request.budget, requiredIds },
            personalStyleDna,
            styleDnaPromptBlock,
            visualCritic: waveAwareVisualCritic,
            boardRenderer: boundBoardRenderer,
            ...(visualAtelierPermitted && typeof visualReplacementSelector === 'function'
              ? { visualReplacementSelector } : {}),
            ...(visualAtelierPermitted && providerRouter ? { providerRouter } : {}),
            ...(photoByteCache ? { photoCache: photoByteCache } : {}),
            maxRounds: 1,
            topCandidatesPerRound: 2,
            parallelCandidates: fastVisualMode,
            deadlineMs: allowedMs,
            excludedItemIds: [...selectedUsedProductIds],
            qualityMap: resolvedQualityMap,
            priceToBudgetCurrency,
          });

          const surgicalNewLooks = [];
          const surgicalNewCritiques = [];
          const polishedReplacementMap = new Map();
          const committedProductIds = new Set(selectedUsedProductIds);
          let surgicalAttemptsCount = 0;
          let rescuedCount = 0;
          let polishedCount = 0;
          const defectsRepaired = [];

          for (let i = 0; i < refinedResults.length; i++) {
            const refined = refinedResults[i];
            const { look: targetLook, mode } = allSurgicalSpecs[i];
            surgicalAttemptsCount += Array.isArray(refined?.attempts)
              ? refined.attempts.filter((a) => a.criticRan).length
              : 0;
            if (!refined?.committed || !refined?.approved || !refined?.look || !refined?.critique) continue;

            // Enforce strict SKU disjointness across concurrent parallel rescues
            const newItemId = refined.selectedItemId ? String(refined.selectedItemId) : null;
            if (request.sourceMode === 'catalog' && newItemId && !pinnedSet.has(newItemId) && committedProductIds.has(newItemId)) {
              continue;
            }
            const rankedFashion = fashionScorer.rankLook(refined.look.items, targetLook.brief) || targetLook.fashion;
            const promotedLook = {
              ...targetLook,
              ...refined.look,
              brief: targetLook.brief,
              briefId: targetLook.briefId,
              fashion: rankedFashion,
              seedScore: rankedFashion?.score ?? targetLook.seedScore,
              surgicalRefinement: {
                mode,
                swappedSlot: refined.swappedSlot,
                replacedItemId: refined.replacedItemId,
                selectedItemId: refined.selectedItemId,
                previousScore: refined.previousScore,
                newScore: refined.newScore,
                defectCategory: parallelTargets[i]?.critique?.defectCategory || null,
              },
            };
            const promotedCritique = {
              ...refined.critique,
              candidateId: promotedLook.id,
            };
            surgicalNewLooks.push(promotedLook);
            surgicalNewCritiques.push(promotedCritique);
            if (mode === 'polish') {
              polishedReplacementMap.set(targetLook.id, promotedLook);
              polishedCount++;
            } else {
              rescuedCount++;
            }
            const repairedDefect = parallelTargets[i]?.critique?.defectCategory;
            if (repairedDefect) {
              defectsRepaired.push(repairedDefect);
            }
            for (const it of promotedLook.items) committedProductIds.add(String(it.id));
            await recordCritiquesToFlywheel([promotedCritique], [promotedLook], [{ candidateId: promotedLook.id, reason: 'approved' }]);
          }

          if (surgicalNewLooks.length > 0) {
            rescueAttempted += surgicalAttemptsCount;
            secondaryCritiques.push(...surgicalNewCritiques);
            const survivingBase = approvedNow
              .filter((x) => !polishedReplacementMap.has(x.id))
              .slice(0, Math.max(0, MAX_VISUAL_CANDIDATES - surgicalNewLooks.length));
            const keepIds = new Set(survivingBase.map((x) => x.id));
            const mergedShortlist = [...survivingBase, ...surgicalNewLooks].slice(0, MAX_VISUAL_CANDIDATES);
            const mergedCritiques = [
              ...primaryCritiques.filter((row) => keepIds.has(row.candidateId)),
              ...surgicalNewCritiques,
            ];
            const reselected = selectVisualDeck(
              { ...retrieval, shortlist: mergedShortlist },
              mergedCritiques,
              reviewOptions,
            );
            const firstDiag = reviewed.diagnostics;
            if (reselected.outfits.length >= reviewed.outfits.length) {
              reviewed = {
                ...reselected,
                diagnostics: {
                  ...reselected.diagnostics,
                  visualAttempted: firstDiag.visualAttempted + surgicalAttemptsCount,
                  visualValid: firstDiag.visualValid + surgicalNewCritiques.length,
                  visualApproved: firstDiag.visualApproved + surgicalNewLooks.length,
                  visualQualityDecisions: [
                    ...(firstDiag.visualQualityDecisions || []),
                    ...(reselected.diagnostics.visualQualityDecisions || []).filter((d) =>
                      surgicalNewLooks.some((s) => s.id === d.candidateId),
                    ),
                  ],
                },
              };
            }
            candidates.push(...surgicalNewLooks);
          }
          if (surgicalAttemptsCount > 0 || surgicalNewLooks.length > 0) {
            modelFashionSelection.surgicalRefinement = {
              attempted: surgicalAttemptsCount,
              approved: surgicalNewLooks.length,
              rescued: rescuedCount,
              polished: polishedCount,
              parallel: true,
              swappedSlots: surgicalNewLooks.map((l) => l.surgicalRefinement?.swappedSlot).filter(Boolean),
              ...(defectsRepaired.length ? { defectsRepaired } : {}),
            };
          }
        }
      }
      // THE FASHION-LEARNING LOOP: The first set of real product photographs
      // sometimes leaves only one poor date look or two generic tee/jeans
      // casual looks. A professional stylist must not stop there or fabricate
      // a third: use the independent model's real refusal reasons to create
      // NEW source-backed combinations, then independently re-judge the new
      // merchandise photos. This is not a numeric boost or a product regex.
      //
      // One bounded extra LLM call, <=3 real looks, <=3 additional photo
      // calls, only on 72s Render staging with a live deadline; never S5.
      if(context.sourceMode==='catalog'&&context.dressCode!=='formal'&&
          modelLed&&typeof selectCatalogRescueCompositions==='function'&&
          Array.isArray(composerPool)&&composerPool.length>=12&&
          typeof photoRescueRemainingMs==='function'&&
          reviewed.outfits.length<3&&
          reviewed.diagnostics.visualValid>=2&&
          photoRescueRemainingMs()>=19000){
        const firstApprovedIds=new Set(
          (reviewed.diagnostics.visualQualityDecisions||[])
            .filter(row=>row.reason==='approved').map(row=>row.candidateId));
        const approvedFirst=candidates.filter(x=>firstApprovedIds.has(x.id));
        const firstProductKeys=new Set(approvedFirst.flatMap(x=>
          (x.items||[]).map(it=>baseProductId(String(it.id)))));
        // Exclude already APPROVED real garments from the NEW proposal pool.
        // The photo judge may still reject the new choices, and if it does
        // the verified original partial deck remains intact.
        const freshPool=composerPool.filter(p=>
          !firstProductKeys.has(baseProductId(String(p.item?.id))));
        // A real Work mobile failure: all 8 initial outfits were SOURCE
        // genuine, but all 8 ORIGINAL PHOTOGRAPHS were rejected. The old
        // correction required >=1 accepted look and therefore never even
        // asked a SECOND AI what new outfit to make. For this specific
        // complete fashion failure, the second studio must SEE ACTUAL new
        // inventory that the first author never saw, together with concrete
        // original photo-veto observations. No new database access and no
        // new aesthetic prohibitions: every source product will again pass
        // strict admission and actual independent PHOTO quality evaluation.
        const failedWholeCollection=reviewed.diagnostics.visualApproved===0;
        const initialSkuKeys=new Set(composerPool.map(p=>
          baseProductId(String(p.item?.id))));
        const excludedKeys=new Set(
          (Array.isArray(request.excludedIds)?request.excludedIds:[])
            .map(id=>baseProductId(String(id))));
        const unexplored=failedWholeCollection&&Array.isArray(catalog)
          ?catalog.filter(item=>item?.isShopItem===true&&
              !initialSkuKeys.has(baseProductId(String(item.id)))&&
              !excludedKeys.has(baseProductId(String(item.id))))
            .map(item=>fashionScorer.prepare(item)).filter(Boolean):[];
        const unfamiliarPool=unexplored.length
          ?sourceBoundCompositionPool([],{additionalItems:unexplored,
              inventoryFirst:true,explorationSlots:4,directions:[],feedbackTaste})
          :[];
        const totallyNew=slots.every(slot=>unfamiliarPool.filter(p=>
          p.slot===slot).length>=3);
        const creativeRetryPool=failedWholeCollection&&totallyNew
          ?unfamiliarPool:freshPool;
        modelFashionSelection.photoRevisionInventory=
          failedWholeCollection
            ?totallyNew?'unseen_source_skus':'source_fallback'
            :'remaining_source_skus';
        // Transfer concrete photographic evidence from the exact FAILED
        // outfit to the autonomous composer. Generic reason codes alone do
        // not tell a stylist whether the shoe shape, proportion or fabric
        // relationship should change. The composer further anonymizes and
        // bounds every observation; real source identity never leaves here.
        const decisions=(reviewed.diagnostics.visualQualityDecisions||[]);
        const reasonById=new Map(decisions.map(d=>[d.candidateId,d.reason]));
        const photoById=new Map(primaryCritiques.map(row=>[row.candidateId,row]));
        const rejectedOutfits=candidates.flatMap(look=>{
          const reason=reasonById.get(look.id),photo=photoById.get(look.id);
          if(!reason||reason==='approved'||!photo)return [];
          return [{
            reason,
            roles:Object.fromEntries(slots.map(slot=>[slot,
              String(look.items.find(it=>it.macroCategory===slot)?.subtype||'')
                .slice(0,32)])),
            observations:photo.slotObservations,
            colors:photo.slotColors,
            relationships:photo.relationships,
            scores:Object.fromEntries(
              ['visualCohesion','styleFit','occasionFit','formalityFit','confidence']
                .map(axis=>[axis,photo[axis]])),
          }];
        }).slice(0,4);
        const feedback={
          reasons:decisions.filter(row=>row.reason!=='approved')
            .map(row=>row.reason).slice(0,8),
          approvedArchitectures:approvedFirst.slice(0,3).map(look=>
            Object.fromEntries(slots.map(slot=>[slot,
              String(look.items.find(it=>it.macroCategory===slot)?.subtype||'')
                .slice(0,32)]))),
          rejectedOutfits,
        };
        let retry={status:'unavailable',looks:[]};
        try{
          retry=await selectCatalogRescueCompositions({
            pool:creativeRetryPool,critiqueFeedback:feedback,directions:aiPlans,feedbackTaste,
            context:{style:context.style,occasion:context.occasion,
              brief:context.request,preferences:context.preferences,
              weatherCelsius:Number.isFinite(context.weather?.temp)
                ?context.weather.temp:null},
            layerRequired:forceLayer||catalogFourItemIntent,
             allowLayer:!noLayer||catalogFourItemIntent,
          });
        }catch{/* always keep the already judged original deck */}
        modelFashionSelection.photoRevisionStatus=
          String(retry?.status||'unavailable').slice(0,32);
        modelFashionSelection.photoRevisionArtist=
          ['nemotron','nemotron_fallback','cross_lab_kimi',
              'nemotron_fast_photo_revision']
            .includes(retry?.providerFamily)?retry.providerFamily:'not_run';
        if(retry?.status==='composed'&&Array.isArray(retry.looks)&&
            photoRescueRemainingMs()>=14000){
          const admitted=await sourceVerifyComposedOutfits({
            looks:retry.looks,request:{...request,requiredIds},requiredIds,
            hardGate,priceToBudgetCurrency,scorer:fashionScorer,
            sourceMode:request.sourceMode,
          });
          const extras=[];
          for(const look of admitted){
            if(extras.length>=3||photoRescueRemainingMs()<13500)break;
            if(candidates.some(x=>x.id===look.id))continue;
            if(explicitColorPreferences&&
              photographicPaletteEvidence(look,context.preferences,requiredIds).blocked)continue;
            if(await permitted(look))extras.push(look);
          }
          modelFashionSelection.photoRevisionAdmitted=extras.length;
          if(extras.length>0&&photoRescueRemainingMs()>=13500){
            const firstDiagnostics=reviewed.diagnostics;
            const allowedMs=Math.max(1000,Math.min(11500,
              Math.floor(photoRescueRemainingMs()-3500)));
            let revisionCritiques=[];
            await prepareVisualWave(extras);
            const revision=await evaluateVisualShortlist(
              {...retrieval,shortlist:extras},request,waveAwareVisualCritic,{
                ...reviewOptions,target:Math.min(3,extras.length),
                criticSignal:AbortSignal.timeout(allowedMs),
                onCritiques:rows=>{revisionCritiques=rows;},
              });
            rescueAttempted+=revision.diagnostics.visualAttempted;
            secondaryCritiques.push(...revisionCritiques);
            const keepFirst=approvedFirst.slice(
              0,Math.max(0,MAX_VISUAL_CANDIDATES-extras.length));
            const keepIds=new Set(keepFirst.map(x=>x.id));
            const allCritiques=[
              ...primaryCritiques.filter(row=>keepIds.has(row.candidateId)),
              ...revisionCritiques,
            ];
            const combined=selectVisualDeck({
              ...retrieval,shortlist:[...keepFirst,...extras],
            },allCritiques,reviewOptions);
            const summary={
              visualAttempted:firstDiagnostics.visualAttempted+
                revision.diagnostics.visualAttempted,
              visualValid:firstDiagnostics.visualValid+
                revision.diagnostics.visualValid,
              visualApproved:firstDiagnostics.visualApproved+
                revision.diagnostics.visualApproved,
              visualAbstained:firstDiagnostics.visualAbstained+
                revision.diagnostics.visualAbstained,
              visualRejected:firstDiagnostics.visualRejected+
                revision.diagnostics.visualRejected,
              rejectedCandidateIds:[...new Set([
                ...(firstDiagnostics.rejectedCandidateIds||[]),
                ...(revision.diagnostics.rejectedCandidateIds||[]),
              ])],
              visualQualityDecisions:[
                ...(firstDiagnostics.visualQualityDecisions||[]),
                ...(revision.diagnostics.visualQualityDecisions||[]),
              ],
              criticFailed:firstDiagnostics.criticFailed||
                revision.diagnostics.criticFailed,
            };
            reviewed=combined.outfits.length>=reviewed.outfits.length
              ?{...combined,diagnostics:{...combined.diagnostics,...summary}}
              :{...reviewed,diagnostics:{...firstDiagnostics,...summary}};
            candidates.push(...extras);
            modelFashionSelection.photoRevisionAttempted=rescueAttempted;
            modelFashionSelection.photoRevisionApproved=
              revision.diagnostics.visualApproved;
          }
        }
      }
      // The first photo review is NOT allowed to define the last available
      // style choice. When seven of eight real formal outfits fail NVIDIA,
      // sample up to four NEW, entirely source-approved real merchandise sets
      // and have the same independent critic inspect their photographs.
      //
      // This correction is Render staging ONLY and runs only if the server
      // still owns a bounded photo time budget; a deadline failure must
      // return the original verified two rather than an HTTP 504. Every final
      // displayed look MUST come from a real passed critic verdict.
      if(context.sourceMode==='catalog'&&context.dressCode==='formal'&&
          modelLed&&typeof photoRescueRemainingMs==='function'&&
          reviewed.outfits.length<3&&
          reviewed.diagnostics.visualValid>=4&&
          reviewed.diagnostics.visualApproved>0&&
          photoRescueRemainingMs()>=17500){
        const approvedIds=new Set(
          (reviewed.diagnostics.visualQualityDecisions||[])
            .filter(row=>row.reason==='approved').map(row=>row.candidateId));
        const approvedFirst=candidates.filter(look=>approvedIds.has(look.id));
        const unreviewed=selectable.filter(look=>
          !candidates.some(x=>x.id===look.id)&&
          (!explicitColorPreferences||
            !photographicPaletteEvidence(look,context.preferences,requiredIds).blocked));
        let extra=chooseFormalPhotoRescueCandidates(
          unreviewed,[],approvedFirst,requiredIds,4);
        // The helper's supplied pool has already excluded ALL judged IDs.
        // The actual reviewer still separately gates every image host.
        const permittedExtra=[];
        for(const look of extra){
          if(photoRescueRemainingMs()<15000)break;
          if(await permitted(look))permittedExtra.push(look);
        }
        extra=permittedExtra;
        if(extra.length>0&&photoRescueRemainingMs()>=14500){
          const allowedMs=Math.max(1000,Math.min(14000,
            Math.floor(photoRescueRemainingMs()-3500)));
          let rescueCritiques=[];
          const firstDiagnostics=reviewed.diagnostics;
          await prepareVisualWave(extra);
          const rescue=await evaluateVisualShortlist(
            {...retrieval,shortlist:extra},request,waveAwareVisualCritic,{
              ...reviewOptions,target:Math.min(3,extra.length),
              criticSignal:AbortSignal.timeout(allowedMs),
              onCritiques:rows=>{rescueCritiques=rows;},
            });
          rescueAttempted+=rescue.diagnostics.visualAttempted;
          secondaryCritiques.push(...rescueCritiques);
          const orderedApproved=[...reviewed.outfits.map(x=>
            candidates.find(c=>c.id===x.id)).filter(Boolean),
            ...approvedFirst].filter((x,i,arr)=>arr.findIndex(y=>y.id===x.id)===i)
            .slice(0,MAX_VISUAL_CANDIDATES-extra.length);
          const judged=[...orderedApproved,...extra];
          const keepIds=new Set(orderedApproved.map(x=>x.id));
          const combinedCritiques=[
            ...primaryCritiques.filter(row=>keepIds.has(row.candidateId)),
            ...rescueCritiques,
          ];
          // SelectVisualDeck is still constrained to EIGHT source identities
          // per execution, and EVERY member has a genuine photo verdict.
          const combined=selectVisualDeck({
            ...retrieval,shortlist:judged,
          },combinedCritiques,reviewOptions);
          const summary={
            visualAttempted:firstDiagnostics.visualAttempted+
              rescue.diagnostics.visualAttempted,
            visualValid:firstDiagnostics.visualValid+
              rescue.diagnostics.visualValid,
            visualApproved:firstDiagnostics.visualApproved+
              rescue.diagnostics.visualApproved,
            visualAbstained:firstDiagnostics.visualAbstained+
              rescue.diagnostics.visualAbstained,
            visualRejected:firstDiagnostics.visualRejected+
              rescue.diagnostics.visualRejected,
            rejectedCandidateIds:[...new Set([
              ...(firstDiagnostics.rejectedCandidateIds||[]),
              ...(rescue.diagnostics.rejectedCandidateIds||[]),
            ])],
            visualQualityDecisions:[
              ...(firstDiagnostics.visualQualityDecisions||[]),
              ...(rescue.diagnostics.visualQualityDecisions||[]),
            ],
            criticFailed:firstDiagnostics.criticFailed||rescue.diagnostics.criticFailed,
          };
          // If provider latency/poor choices made the second wave worse,
          // NEVER discard an already verified original 1-2 outfit deck.
          reviewed=combined.outfits.length>=reviewed.outfits.length
            ? {...combined,diagnostics:{...combined.diagnostics,...summary}}
            : {...reviewed,diagnostics:{...firstDiagnostics,...summary}};
          candidates.push(...extra);
          modelFashionSelection.photoRescueAttempted=rescueAttempted;
          modelFashionSelection.photoRescueApproved=rescue.diagnostics.visualApproved;
        }
      }
      // THIRD artistic decision: independently photographed outfits are
      // each individually acceptable, but three similar blazer uniforms
      // do NOT automatically make a professionally curated collection.
      // Let a separate AI director choose the best *whole portfolio* using
      // the critic's actual per-slot PHOTO observations and relationships,
      // not catalog keyword heuristics or invented products. This advisor
      // can return fewer, more worthwhile looks, or select three compelling
      // candidates from a larger pool of already approved looks.
      // If unavailable, keep the original independently approved deck.
      if((modelLed||visualAtelierStatus==='applied')&&typeof selectPhotoApprovedPortfolio==='function'&&
          reviewed.diagnostics.visualValid>=3){
        // Deduplicate by candidateId so surgical rescues never double-enter selectVisualDeck
        const allCritiques=[...new Map(
          [...primaryCritiques,...secondaryCritiques]
            .filter(c=>c&&typeof c.candidateId==='string')
            .map(c=>[c.candidateId,c])
        ).values()];
        const approvedIds=new Set(
          (reviewed.diagnostics.visualQualityDecisions||[])
            .filter(row=>row.reason==='approved').map(row=>row.candidateId));
        // Always include currently selected outfits first so rescued/polished looks
        // stay within the 8-candidate editorial window.
        const selectedPriority=reviewed.outfits
          .map(o=>candidates.find(c=>c.id===o.id)).filter(Boolean);
        const otherApproved=candidates.filter(c=>
          approvedIds.has(c.id)&&!selectedPriority.some(s=>s.id===c.id));
        const approvedLooks=[...selectedPriority,...otherApproved]
          .slice(0,MAX_VISUAL_CANDIDATES);
        // A REAL iPhone Classic/Work paid run at 84ba6a8 had 2/9 PHOTO
        // approvals and ~40 seconds of engine budget left. The independent
        // whole-collection fashion editor was NEVER invoked, because this
        // artificial >=3 gate short-circuited it. Exactly two approved
        // photographed looks are a VALID editorial comparison: ask the AI
        // whether they are truly different and what artistic direction the
        // third must take. Any NEW SKU idea STILL needs real photo approval.
        if(approvedLooks.length>=2){
          // The menu is a real, finite, ALREADY VERIFIED set of cohesive
          // portfolios. This is an existence proof, not a new taste veto:
          // the AI now exercises its own fashion judgment among feasible
          // 3/2/1-look collections without producing an impossible trio.
          const verifiedPortfolios=verifiedPhotoEditorialPortfolios(
            approvedLooks,allCritiques,reviewOptions);
          let decision;
          try{
            decision=await selectPhotoApprovedPortfolio({
              looks:approvedLooks,critiques:allCritiques,
              portfolios:verifiedPortfolios,creativePlans:aiPlans,
              context:{style:context.style,occasion:context.occasion,
                brief:context.request,preferences:context.preferences},
            });
          }catch{decision={status:'unavailable'};}
          const editorial={
            status:String(decision?.status||'not_available').slice(0,32),
            approvedSeen:approvedLooks.length,
            eligibleTriples:verifiedPortfolios.filter(p=>p.size===3).length,
            eligiblePairs:verifiedPortfolios.filter(p=>p.size===2).length,
            eligibleSingles:verifiedPortfolios.filter(p=>p.size===1).length,
            chosen:0,
            visualJury:['applied','not_run','image_unavailable',
              'invalid_selection','timeout','provider_unavailable','unavailable']
              .includes(decision?.visualJury)?decision.visualJury:'not_run',
            independentJury:['not_run','agreed','narrowed',
              'disagreed','unavailable','standalone',
              'arbitrated_second','arbitrated_primary'].includes(decision?.independentJury)
              ?decision.independentJury:'not_run',
            independentVoteSize:Number.isInteger(decision?.independentVoteSize)
              ?Math.max(1,Math.min(3,decision.independentVoteSize)):null,
            visualMediaStatus:['ready','not_run','invalid_input',
              'unauthorized_or_missing','deadline','source_missing',
              'photo_processing','oversized']
              .includes(decision?.visualMediaStatus)
              ?decision.visualMediaStatus:'not_run',
          };
          if(decision?.status==='selected'&&Array.isArray(decision.tokens)){
            const chosen=[...new Set(decision.tokens)]
              .map(t=>/^L[0-9]{2}$/.test(t)?
                approvedLooks[Number(t.slice(1))]:null).filter(Boolean)
              .slice(0,3);
            if(chosen.length===decision.tokens.length){
              // Replay ORIGINAL NVIDIA verdicts against precisely the
              // editor-chosen candidates. Invalid novelty, duplicate SKUs
              // or other structural failures CANNOT be approved by the AI.
              const replay=selectVisualDeck(
                {...retrieval,shortlist:chosen},allCritiques,
                {...reviewOptions,target:chosen.length,
                  onCritiques:undefined});
              if(replay.outfits.length===chosen.length){
                const byId=new Map(replay.outfits.map(x=>[x.id,x]));
                reviewed={...reviewed,
                  status:replay.status,
                  outfits:chosen.map(x=>byId.get(x.id))};
                editorial.chosen=chosen.length;
                editorial.status='applied';
              } else editorial.status='invalid_combination';
            } else editorial.status='invalid_selection';
          }
          // SECOND TRUE CREATIVE DECISION, ONLY on isolated 72s staging.
          // The independent photographic COLLECTION editor may identify
          // exactly what novel silhouette is MISSING after selecting only
          // two of >=3 already NVIDIA-approved near-clones. The original
          // source SKU artist gets that image-observed gap, proposes unused
          // SKUs and must earn NEW independent photographic approval.
          // No title regex bans, no relaxed quality floor, no weak padding.
          // If any step fails or time runs out, retain the fully photo-
          // verified original 1–2 chosen outfits completely unchanged.
          editorial.feedbackRevision='not_run';
          // Real 120B VLM JSON_OBJECT often chooses the correct verified
          // two-look F-token but omits the optional free-text gap. The model
          // has STILL seen their true source-product JPEGs and decided these
          // two are worth keeping; the independent photo critic also supplied
          // exact garment-color/material/relationship observations.
          // Do not let a missing JSON field BLOCK a real next creative
          // decision: pass only those originally photographed observations
          // to the next AI SKU designer. A TEXT-only editor cannot trigger
          // this evidence fallback or pretend to have seen the pictures.
          const explicitEditorialGap=typeof decision?.creativeGap==='string'&&
            decision.creativeGap.length>=18;
          const actualPhotoEditorialDecision=
            decision?.visualJury==='applied'&&
            decision?.visualMediaStatus==='ready';
          // In fastVisualMode, skip slow redundant legacy Stage 3B recomposition when
          // 3 architecturally distinct, visually verified high-scoring looks are ALREADY secured!
          const skipRedundantRecomposition = Boolean(
            fastVisualMode
            && editorial.eligibleTriples > 0
            && !explicitEditorialGap
            && reviewed.outfits.length >= 2,
          );
          if(!skipRedundantRecomposition&&editorial.status==='applied'&&editorial.chosen<3&&
              (explicitEditorialGap||actualPhotoEditorialDecision)&&
              request.sourceMode==='catalog'&&
              Array.isArray(composerPool)&&
              typeof selectCatalogRescueCompositions==='function'&&
              typeof photoRescueRemainingMs==='function'&&
              photoRescueRemainingMs()>=22500){
            const remainingPhotoQuota=Math.max(0,
              MAX_VISUAL_CANDIDATES+3-
              (reviewed.diagnostics.visualAttempted||0));
            const photoQuota=Math.min(3,remainingPhotoQuota);
            const alreadyApprovedProductKeys=new Set(approvedLooks.flatMap(
              look=>(look.items||[]).map(it=>baseProductId(String(it.id)))));
            const freshPool=composerPool.filter(token=>
              !alreadyApprovedProductKeys.has(
                baseProductId(String(token.item?.id))));
            // The *first* 120B designer only saw up to 12 source SKUs/slot.
            // Real iPhone Date night repeatedly made cardigan + chinos and
            // a second critique of the SAME 48 already-overused products
            // approved zero replacements. The entire already-discovered
            // ~400-SKU trusted inventory is available here without NEW DB
            // calls. Let a photo-critic-informed SECOND independent creator
            // explore previously UNSEEN merchandise (new textures, shapes,
            // layers and shoe constructions), not recirculate stale tokens.
            // Always re-prepare genuine source rows and re-apply original
            // SKU/stock/budget/merchant/physical/PHOTO gates afterwards.
            const initialComposerProducts=new Set(composerPool.map(token=>
              baseProductId(String(token.item?.id))));
            const forbiddenSourceIds=new Set(
              (Array.isArray(request.excludedIds)?request.excludedIds:[])
                .map(id=>baseProductId(String(id))));
            const unseenPrepared=Array.isArray(catalog)?catalog
              .filter(item=>item?.isShopItem===true&&
                !forbiddenSourceIds.has(baseProductId(String(item.id)))&&
                !initialComposerProducts.has(baseProductId(String(item.id)))&&
                !alreadyApprovedProductKeys.has(baseProductId(String(item.id))))
              .map(item=>fashionScorer.prepare(item)).filter(Boolean):[];
            // PHOTO-informed second creative decision: do not seed the
            // unseen SKU palette with the original Director concepts that
            // just produced the repetitive first audition. Present diverse,
            // already source-prepared garment architectures; new fashion
            // choices and whole-look photo verdicts remain model-led.
            const unseenPool=sourceBoundCompositionPool([],{
              additionalItems:unseenPrepared,inventoryFirst:true,
              explorationSlots:4,directions:[],feedbackTaste,
            });
            // Never replace a viable original correction menu with a sparse
            // sample. This uses no new provider/SQL requests and does not
            // change ANY safety/quality floor or paid-photo budget.
            const unseenFeasible=slots.every(slot=>
              unseenPool.filter(p=>p.slot===slot).length>=3);
            const correctionPool=unseenFeasible?unseenPool:freshPool;
            editorial.feedbackInventory=unseenFeasible
              ?'unseen_source_skus':'original_source_skus';
            const enoughFresh=slots.every(slot=>
              correctionPool.filter(p=>p.slot===slot).length>=3);
            if(photoQuota>0&&enoughFresh){
              editorial.feedbackRevision='attempted';
              // selectVisualDeck returns display-ready look shells with
              // concept/evidence but WITHOUT the original brief+fashion.
              // Second portfolio feasibility replays MUST use the exact
              // initial approved SOURCE candidates, never display shells.
              const originalChosen=reviewed.outfits.flatMap(look=>{
                const source=candidates.find(x=>x.id===look.id);
                return source?[source]:[];
              });
              const reasons=(reviewed.diagnostics.visualQualityDecisions||[])
                .filter(row=>row.reason!=='approved').map(row=>row.reason).slice(0,6);
              const selectedArchitectures=originalChosen.slice(0,2).map(look=>
                Object.fromEntries(slots.map(slot=>[slot,
                  String(look.items?.find(it=>it.macroCategory===slot)?.subtype||'')
                    .slice(0,32)])));
              // No untrusted raw photo text/IDs are shipped to the second
              // designer: the dedicated SKU composer whitelists slots,
              // colors, scores and bounded photographic observations.
              const approvedPhotoEvidence=originalChosen.slice(0,2).flatMap(look=>{
                const photo=allCritiques.find(x=>
                  x.candidateId===look.id&&x.reject!==true);
                if(!photo)return [];
                return [{
                  roles:Object.fromEntries(slots.map(slot=>[slot,
                    String(look.items?.find(it=>it.macroCategory===slot)?.subtype||'')
                      .slice(0,32)])),
                  observations:photo.slotObservations,
                  colors:photo.slotColors,
                  relationships:photo.relationships,
                  scores:Object.fromEntries(
                    ['visualCohesion','styleFit','occasionFit',
                      'formalityFit','confidence'].map(axis=>[axis,photo[axis]])),
                }];
              });
              editorial.feedbackSource=explicitEditorialGap
                ?'visual_editor_gap':'approved_photo_evidence';
              let retry=null;
              try{
                retry=await selectCatalogRescueCompositions({
                  pool:correctionPool,
                  critiqueFeedback:{reasons,
                    editorPhotoGap:explicitEditorialGap
                      ?decision.creativeGap:undefined,
                    approvedArchitectures:selectedArchitectures,
                    approvedPhotoEvidence},
                  directions:aiPlans,feedbackTaste,
                  context:{style:context.style,occasion:context.occasion,
                    brief:context.request,preferences:context.preferences,
                    weatherCelsius:Number.isFinite(context.weather?.temp)
                      ?context.weather.temp:null},
                  layerRequired:forceLayer||catalogFourItemIntent,
             allowLayer:!noLayer||catalogFourItemIntent,
                });
              }catch{/* preserve original PHOTO approved set */}
              editorial.feedbackRevisionStatus=
                String(retry?.status||'unavailable').slice(0,32);
              editorial.feedbackRevisionArtist=
                ['nemotron','nemotron_fallback','cross_lab_kimi',
              'nemotron_fast_photo_revision']
                  .includes(retry?.providerFamily)?retry.providerFamily:'not_run';
              if(retry?.status==='composed'&&Array.isArray(retry.looks)&&
                  photoRescueRemainingMs()>=16000){
                const validated=await sourceVerifyComposedOutfits({
                  looks:retry.looks,request:{...request,requiredIds},
                  requiredIds,hardGate,priceToBudgetCurrency,
                  scorer:fashionScorer,sourceMode:request.sourceMode,
                });
                const extras=[];
                for(const look of validated){
                  if(extras.length>=photoQuota||photoRescueRemainingMs()<15000)break;
                  if(candidates.some(c=>c.id===look.id))continue;
                  if(look.items.some(it=>alreadyApprovedProductKeys.has(
                       baseProductId(String(it.id)))))continue;
                  if(explicitColorPreferences&&
                    photographicPaletteEvidence(look,context.preferences,
                      requiredIds).blocked)continue;
                  if(await permitted(look))extras.push(look);
                }
                editorial.feedbackRevisionAdmitted=extras.length;
                if(extras.length>0&&photoRescueRemainingMs()>=14500){
                  const allowedMs=Math.max(1000,Math.min(8200,
                    Math.floor(photoRescueRemainingMs()-8300)));
                  let extraCritiques=[];
                  let revised=null;
                  try{
                    revised=await evaluateVisualShortlist(
                      {...retrieval,shortlist:extras},request,visualCritic,{
                        ...reviewOptions,target:extras.length,
                        criticSignal:AbortSignal.timeout(allowedMs),
                        onCritiques:rows=>{extraCritiques=rows;},
                      });
                  }catch{/* independent photo veto: original deck remains */}
                  editorial.feedbackRevisionAttempted=
                    revised?.diagnostics?.visualAttempted||0;
                  editorial.feedbackRevisionApproved=
                    revised?.diagnostics?.visualApproved||0;
                  if(revised?.outfits?.length>0&&
                      photoRescueRemainingMs()>=7300){
                    const acceptedExtraIds=new Set(
                      (revised.diagnostics.visualQualityDecisions||[])
                        .filter(row=>row.reason==='approved')
                        .map(row=>row.candidateId));
                    const approvedExtra=extras.filter(x=>
                      acceptedExtraIds.has(x.id));
                    // Reopen the original full source/photo feasibility menu:
                    // the new VLM editor can select only ORIGINAL approved
                    // looks + independently photo-accepted alternatives.
                    const allApproved=[...originalChosen,...approvedExtra]
                      .slice(0,MAX_VISUAL_CANDIDATES);
                    const allCritiquesRevised=[
                      ...allCritiques,...extraCritiques,
                    ];
                    const newMenus=verifiedPhotoEditorialPortfolios(
                      allApproved,allCritiquesRevised,reviewOptions);
                    if(approvedExtra.length>0&&newMenus.length>0){
                      let revisedDecision=null;
                      try{
                        revisedDecision=await selectPhotoApprovedPortfolio({
                          looks:allApproved,critiques:allCritiquesRevised,
                          portfolios:newMenus,
                          context:{style:context.style,occasion:context.occasion,
                            brief:context.request,preferences:context.preferences},
                        });
                      }catch{/* original editorial deck remains */}
                      if(revisedDecision?.status==='selected'&&
                        Array.isArray(revisedDecision.tokens)){
                        const rescored=[...new Set(revisedDecision.tokens)]
                          .map(token=>/^L[0-9]{2}$/.test(token)
                            ?allApproved[Number(token.slice(1))]:null)
                          .filter(Boolean).slice(0,3);
                        if(rescored.length===revisedDecision.tokens.length&&
                          rescored.some(look=>approvedExtra.some(x=>x.id===look.id))){
                          const replay=selectVisualDeck(
                            {...retrieval,shortlist:rescored},
                            allCritiquesRevised,
                            {...reviewOptions,target:rescored.length,
                              onCritiques:undefined});
                          if(replay.outfits.length===rescored.length){
                            const replayById=new Map(
                              replay.outfits.map(x=>[x.id,x]));
                            const first=reviewed.diagnostics;
                            reviewed={...reviewed,status:replay.status,
                              outfits:rescored.map(x=>replayById.get(x.id)),
                              diagnostics:{...first,
                                visualAttempted:first.visualAttempted+
                                  (revised.diagnostics.visualAttempted||0),
                                visualValid:first.visualValid+
                                  (revised.diagnostics.visualValid||0),
                                visualApproved:first.visualApproved+
                                  (revised.diagnostics.visualApproved||0),
                                visualRejected:first.visualRejected+
                                  (revised.diagnostics.visualRejected||0),
                                visualAbstained:first.visualAbstained+
                                  (revised.diagnostics.visualAbstained||0),
                                rejectedCandidateIds:[...new Set([
                                  ...(first.rejectedCandidateIds||[]),
                                  ...(revised.diagnostics.rejectedCandidateIds||[]),
                                ])],
                                visualQualityDecisions:[
                                  ...(first.visualQualityDecisions||[]),
                                  ...(revised.diagnostics.visualQualityDecisions||[]),
                                ],
                              }};
                            candidates.push(...extras);
                            editorial.chosen=rescored.length;
                            editorial.feedbackRevision='applied';
                            // The SECOND real PHOTO portfolio decision is
                            // the one the customer actually sees. Its different-
                            // lab jury (not the earlier F-token vote) must
                            // determine the emitted monitoring receipt.
                            if(['not_run','agreed','narrowed','disagreed',
                                'unavailable','standalone',
                                'arbitrated_second','arbitrated_primary']
                                .includes(revisedDecision.independentJury)){
                              editorial.independentJury=
                                revisedDecision.independentJury;
                              editorial.independentVoteSize=
                                Number.isInteger(revisedDecision.independentVoteSize)
                                ?Math.max(1,Math.min(3,revisedDecision.independentVoteSize))
                                :null;
                            }
                            editorial.status='applied';
                          }
                        }
                      }
                    }
                  }
                }
              }
            }else editorial.feedbackRevision='insufficient_safe_capacity';
          }
          if(reviewed.outfits.length<3&&editorial.eligibleTriples>0&&
              (editorial.visualJury!=='not_run'||editorial.independentJury==='narrowed'||editorial.status!=='applied'||fastVisualMode)){
            const chosenIds=new Set(reviewed.outfits.map(x=>x?.id).filter(Boolean));
            const triples=verifiedPortfolios.filter(p=>p.size===3);
            const bestTriple=triples.find(p=>
              p.orderedLooks.map(t=>approvedLooks[Number(t.slice(1))]?.id)
                .filter(Boolean).filter(id=>chosenIds.has(id)).length===chosenIds.size
            )||triples[0];
            if(bestTriple){
              const tripleLooks=bestTriple.orderedLooks
                .map(t=>approvedLooks[Number(t.slice(1))]).filter(Boolean);
              const replay=selectVisualDeck(
                {...retrieval,shortlist:tripleLooks},allCritiques,
                {...reviewOptions,target:3,onCritiques:undefined});
              if(replay.outfits.length===3){
                const byId=new Map(replay.outfits.map(x=>[x.id,x]));
                reviewed={...reviewed,status:replay.status,
                  outfits:tripleLooks.map(x=>byId.get(x.id)).filter(Boolean)};
                editorial.chosen=reviewed.outfits.length;
                editorial.status='applied';
                editorial.restoredVerifiedTriple=true;
              }
            }
          }
          modelFashionSelection.photoEditorial=editorial;
        }
      }
      visualQualityDecisions = Array.isArray(reviewed.diagnostics.visualQualityDecisions)
        ? reviewed.diagnostics.visualQualityDecisions.slice(
            0,reviewedLimit+rescueAttempted) : [];
      visualVerdict = reviewed.diagnostics.visualValid > 0 ? 'JUDGED' : 'ABSTAINED';
      const rejected = new Set(reviewed.diagnostics.rejectedCandidateIds);
      // The hosted critic has already applied visual quality, confidence,
      // explicit veto and cross-look novelty gates to its <=4 candidates.
      // Its approved *deck*, not just its lead, is the authoritative result.
      // Previously the fashion caller ignored that verdict deck and showed
      // original items (or a fresh, unjudged replacement after a veto).
      // That made NVIDIA_APPLIED true while the user's actual third look
      // could have failed visual evaluation. Never launder that evidence.
      //
      // A successful partial review yields an honestly partial deck. If all
      // returned verdicts fail the visual quality gate, return no looks:
      // server reports quality failure rather than reinstating an unsafe
      // deterministic outfit. If the provider returns no valid verdict at
      // all, retain deterministic recommendations with ABSTAINED status,
      // so a media/network outage does not become a false fashion veto.
      const byId = new Map(candidates.map(look => [look.id, look]));
      for (const approved of reviewed.outfits) {
        if (Array.isArray(approved.evidence)) {
          visualEvidenceById.set(approved.id, approved.evidence);
          if (approved.referenceMode) visualReferenceModeById.set(approved.id, approved.referenceMode);
        }
      }
      if (reviewed.diagnostics.visualValid > 0) {
        selected = reviewed.outfits.map(({ id }) => byId.get(id)).filter(Boolean);
        // Best-possible-match rescue when the visual critic returns valid verdicts
        // but approves 0 candidates: never fail the entire request with 0 outfits
        // when real source-verified candidates exist. Keep visual approval counts
        // and visualEvidence 100% honest (0 approved, 0 displayedEvidence) while
        // selecting the highest-scoring real looks from the evaluated pool.
        if (selected.length === 0 && (candidates.length > 0 || selectable.length > 0)) {
          const allVerdicts = [
            ...(Array.isArray(primaryCritiques) ? primaryCritiques : []),
            ...(Array.isArray(secondaryCritiques) ? secondaryCritiques : []),
          ].filter(Boolean);
          const verdictById = new Map(allVerdicts.map((v) => [v.candidateId, v]));
          const decisionById = new Map((visualQualityDecisions || []).map((d) => [d.candidateId, d]));
          const isHardDefective = (look) => {
            const v = verdictById.get(look.id);
            const d = decisionById.get(look.id);
            return Boolean(
              d?.reason === 'photo_quality_defect' ||
              v?.defectCategory === 'photo_quality_defect' ||
              d?.reason === 'excluded_visual_color',
            );
          };
          const visualBestScore = (look) => {
            const v = verdictById.get(look.id);
            const d = decisionById.get(look.id);
            const hardPhotoDefect = d?.reason === 'photo_quality_defect' || v?.defectCategory === 'photo_quality_defect';
            const excludedColor = d?.reason === 'excluded_visual_color';
            const axisMean = v
              ? ((Number(v.visualCohesion) || 0) + (Number(v.styleFit) || 0) +
                 (Number(v.occasionFit) || 0) + (Number(v.formalityFit) || 0)) / 4
              : 0;
            return (hardPhotoDefect ? -2 : 0) + (excludedColor ? -1 : 0) +
              axisMean + 0.35 * (Number(look.fashion?.score) || 0);
          };
          const uniquePool = [...new Map(
            [...candidates, ...selectable].map((look) => [look.id, look]),
          ).values()];
          const cleanVisualPool = uniquePool.filter((look) => !isHardDefective(look));
          const defectiveVisualPool = uniquePool.filter((look) => isHardDefective(look));
          // Pick strictly by visualBestScore (clean photos first; never let
          // raw fashion.score re-sort a photo-defective look ahead of clean ones).
          selected = topUpBestMatchDeck([], cleanVisualPool, { target: 3, scoreOf: visualBestScore });
          if (selected.length < 3 && defectiveVisualPool.length > 0) {
            selected = topUpBestMatchDeck(selected, defectiveVisualPool, { target: 3, scoreOf: visualBestScore });
          }
          if (selected.length > 0) {
            visualQualityFallback = true;
            fallbackReason = fallbackReason || 'visual_critic_zero_approvals';
            relaxedConstraints.push('visual_critic_strict_floor');
          }
        }
      } else if (selected.length === 0 && (candidates.length > 0 || selectable.length > 0)) {
        selected = topUpBestMatchDeck([], [...candidates, ...selectable], { target: 3 });
      }
      let unreviewedFillAdded = 0;
      if (allowUnreviewedVisualFill && request.sourceMode === 'catalog' &&
          requiredIds.length === 0 && selected.length === 2 &&
          (reviewed.diagnostics.visualApproved ?? 0) >= 2) {
        // All cards in `selectable` passed the source, image, identity,
        // price/budget, weather, style and merchant gates already. The only
        // eligible third is UNREVIEWED, never a photo/model failure from the
        // batch, and it must be structurally distinct from BOTH approved
        // cards. This is a disclosed ranking fallback, not an AI approval.
        const judgedIds = new Set(candidates.map(look => look.id));
        const ranked = [...selectable].sort((a,b) =>
          (b.fashion?.score ?? -Infinity) - (a.fashion?.score ?? -Infinity));
        const minScore = (selected[0].fashion?.score ?? -Infinity) - VISUAL_CHALLENGER_QUALITY_WINDOW;
        // One unjudged fallback, NEVER an image-inaccessible fallback.
        // Check at most twelve structurally eligible alternatives to bound
        // CDN requests/latency and leave NVIDIA's eight paid calls untouched.
        let inspected=0;
        for(const next of ranked){
          if(judgedIds.has(next.id) || !Number.isFinite(next.fashion?.score) ||
              next.fashion.score < minScore ||
              !selected.every(other => independentOutfitDirection(next,other,requiredIds) &&
                Math.max(next.items.length,other.items.length) - overlaps(next,other) >= 2))continue;
          if(++inspected>12)break;
          if(typeof canDisplayOutfit==='function'){
            let available=false;
            try {available=await canDisplayOutfit(next)===true;}catch{available=false;}
            if(!available)continue;
          }
          selected=[...selected,next];unreviewedFillAdded=1;break;
        }
      }
      visualReviewCoverage = {
        mode: 'displayed_deck',
        inferenceCandidateCap: reviewedLimit+rescueAttempted,
        attempted: reviewed.diagnostics.visualAttempted,
        valid: reviewed.diagnostics.visualValid,
        rejected: rejected.size,
        approved: reviewed.diagnostics.visualApproved,
        // Only an approved, actually displayed look has review evidence.
        displayedEvidence: selected.filter(look => visualEvidenceById.has(look.id)).length,
        aiCreativeDirectorJudged: candidates.filter(look => aiBriefIds.has(look.briefId)).length,
        // Only server-generated art-slot numbers, NEVER SKU ids, user data,
        // private photos or raw AI fashion text in the safe audit receipt.
        aiCreativePlansJudged:aiPlans.flatMap((plan,index)=>
          candidates.some(look=>look.briefId===canonicalBriefId(plan.id))
            ?[index+1]:[]),
        aiCreativeDirectorDisplayed: selected.filter(look => aiBriefIds.has(look.briefId)).length,
        fallbackUnreviewed: reviewed.diagnostics.visualValid === 0 || unreviewedFillAdded > 0 || visualQualityFallback,
        ...(visualQualityFallback ? { visualQualityFallback: true } : {}),
        unreviewedFillAdded,
      };
    }
  } else if (selected.length >= 1 && typeof visualCritic === 'function' && typeof canJudgeOutfit === 'function' && await permitted(selected[0])) {
    const lead = selected[0];
    const alternatives = selectable.filter((candidate) =>
      !selected.includes(candidate) && Math.abs(candidate.fashion.score - lead.fashion.score) <= TIE_MARGIN &&
      selected.slice(1).every((look) => Math.max(look.items.length, candidate.items.length) - overlaps(look, candidate) >= 2))
      .sort((a, b) => b.fashion.score - a.fashion.score);
    let judged = false;
    for (const alternate of alternatives) {
      if (!await permitted(alternate)) continue;
      const result = await evaluateVisualShortlist({ ...retrieval, shortlist: [lead, alternate] }, request, visualCritic, { target: 1 });
      visualVerdict = result.diagnostics.visualValid === 2 ? 'JUDGED' : 'ABSTAINED';
      const rejected = new Set(result.diagnostics.rejectedCandidateIds);
      if (visualVerdict === 'JUDGED' && result.outfits[0]) {
        visualWinner = result.outfits[0];
        if (visualWinner.id === alternate.id) selected = [alternate, ...selected.slice(1)];
      } else if (rejected.has(lead.id)) {
        selected = chooseDeck(selectable, deckContext, rejected);
      }
      judged = true;
      break;
    }
    if (!judged) {
      // No close alternative: confirm the lead alone in one bounded
      // single-candidate batch. The strongest finalist still gets a real
      // visual verdict (confirm or veto) instead of the critic never
      // running; at most one provider batch is spent here.
      const result = await evaluateVisualShortlist({ ...retrieval, shortlist: [lead] }, request, visualCritic, { target: 1 });
      visualVerdict = result.diagnostics.visualValid === 1 ? 'JUDGED' : 'ABSTAINED';
      const rejected = new Set(result.diagnostics.rejectedCandidateIds);
      if (visualVerdict === 'JUDGED' && result.outfits[0]) {
        visualWinner = result.outfits[0];
      } else if (rejected.has(lead.id)) {
        selected = chooseDeck(selectable, deckContext, rejected);
      }
    }
  }
  const directions = labelCreativeDirections(selected, creativeMetrics(deckContext));
  const allKnownCritiques = [
    ...(typeof primaryCritiques !== 'undefined' && Array.isArray(primaryCritiques) ? primaryCritiques : []),
    ...(typeof secondaryCritiques !== 'undefined' && Array.isArray(secondaryCritiques) ? secondaryCritiques : []),
  ];
  const critiqueByLookId = new Map(allKnownCritiques.filter(Boolean).map((c) => [c.candidateId, c]));
  const matchedBriefs = selected.map((look, idx) =>
    aiPlans.find((p) => canonicalBriefId(p.id) === look.briefId) || look.brief || aiPlans[idx] || null,
  );
  const matchedVerdicts = selected.map((look) => critiqueByLookId.get(look.id) || look.visualCritique || null);
  const copy = editorialDeckCopy(selected, { ...context, personalStyleDna }, directions, {
    personalStyleDna,
    creativeBriefs: matchedBriefs,
    visualVerdicts: matchedVerdicts,
  });
  return {
    status: selected.length === 3 ? 'complete' : selected.length ? 'partial' : 'no_feasible_looks',
    outfits: selected.map((look, index) => {
      return {
        id: look.id, items: look.items, description: copy[index].description,
        stylistNote: copy[index].stylistNote,
        whyItFlattersYou: copy[index].whyItFlattersYou,
        stylingTips: copy[index].stylingTips,
        colorStory: copy[index].colorStory,
        silhouetteFormula: copy[index].silhouetteFormula,
        concept: { ...copy[index].concept, referenceId: reference?.referenceId ?? null },
        direction: directions[index],
        fashion: look.fashion,
        ...(look.surgicalRefinement ? { surgicalRefinement: look.surgicalRefinement } : {}),
        ...(look.fashionQuality || look.fashion?.fashionQuality ? {
          fashionQuality: look.fashionQuality || look.fashion?.fashionQuality,
        } : {}),
        ...(visualReferenceModeById.has(look.id)
          ? { visualReferenceMode: visualReferenceModeById.get(look.id) } : {}),
        ...(visualEvidenceById.has(look.id)
          ? { visualEvidence: visualEvidenceById.get(look.id) }
          : visualWinner?.id === look.id ? { visualEvidence: visualWinner.evidence } : {}),
      };
    }),
    diagnostics: { ...retrieval.diagnostics, editorialRegister: { version: EDITORIAL_REGISTER_VERSION, rejected: editorialVetoes, eligible: selectable.length }, visualVerdict,
      directionVersion: DIRECTION_VERSION,
      editorialQualityVersion: EDITORIAL_QUALITY_VERSION,
      fashionQualityVersion: FASHION_QUALITY_VERSION,
      fashionFinishVersion: FASHION_FINISH_VERSION,
      conceptFidelityVersion: CONCEPT_FIDELITY_VERSION,
      deckCopyVersion: DECK_COPY_VERSION,
      feedbackTasteVersion: FEEDBACK_TASTE_VERSION,
      feedbackTasteActive: !!(feedbackTaste && feedbackTaste.active),
      visualAtelierStatus,
      ...(visualAtelierDetails ? { visualAtelier: visualAtelierDetails } : {}),
      modelFashionSelection,
      ...(visualReviewCoverage ? { visualReviewCoverage } : {}),
      ...(visualQualityDecisions ? { visualQualityDecisions } : {}),
      directions: directions.map((d) => d.id),
      qualifiedDirections: directions.filter((d) => d.qualified).length,
      // Measurable actual displayed architecture, not cosmetic direction
      // labels. Unknown/pinned layer evidence remains null.
      displayedLayerArchitectures: selected.map(look=>outerwearArchetype(look,requiredIds)),
      distinctLayerArchitectures: new Set(selected.map(look=>
        outerwearArchetype(look,requiredIds)).filter(Boolean)).size,
      aiCreativeDirectorBriefs: aiPlans.length,
      aiCreativeDirectorEligible: selectable.filter(look => aiPlans.some(plan => look.briefId === canonicalBriefId(plan.id))).length,
      aiCreativePlansEligible:aiPlans.flatMap((plan,index)=>
        selectable.some(look=>look.briefId===canonicalBriefId(plan.id))
          ?[index+1]:[]),
      aiCreativeDirectorDisplayed: selected.filter(look => aiPlans.some(plan => look.briefId === canonicalBriefId(plan.id))).length,
      neighborBriefs: neighborHouse.length,
      shortlistMix: { ...layerMix, best: ordered[0] ?? null, top20cutoff: ordered[19] ?? null },
      ...(fallbackTier > 0 || visualQualityFallback ? {
        bestMatchFallback: true,
        fallbackTier,
        fallbackReason,
        relaxedConstraints: [...new Set(relaxedConstraints)],
      } : {}),
      ...(visualQualityFallback ? { visualQualityFallback: true } : {}),
      ...(sparseWardrobePartialSlots ? {
        sparseWardrobePartialSlots: true,
        missingWardrobeSlots,
      } : {}),
      ...(selected.length > 0 && selected.length < 3 ? { inventoryLimited: true } : {}),
      ...(floor.limited ? { exclusionQualityLimited: true } : {}) },
  };
}
