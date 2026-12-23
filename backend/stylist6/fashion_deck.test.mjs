import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import { adjacentCreativeStyles, applyExclusionQualityFloor, buildPriceProfile, elevatedBasePolishPenaltyForLook, ELEVATED_BASE_POLISH_PENALTY, elevatedFootwearRegisterContext, fashionStylingContext, polishedEveningLayerRequired, footwearRegisterPenaltyForLook, FOOTWEAR_REGISTER_PENALTY, pricePenaltyForLook, unbudgetedPriceSeedAdjustment, UNBUDGETED_PRICE_PENALTY_MAX, explicitlyRequestsLuxury, priceFreshnessPenaltyForLook, PRICE_FRESHNESS_PENALTY_MAX, rankVisualChallengerPool, visualArchitectureCapacity, visualRescueTripleCount, visualProductUniqueTripleCount, visualPortfolioSingleVetoResilience, assembleFormalPhotoProbePortfolio, chooseFormalPhotoRescueCandidates, verifiedPhotoEditorialPortfolios, chooseIndependentPhotoReviewTrio, assembleIndependentVisualPortfolio, directorSlatePreview, workoutItemTruthReason, freezingCatalogVestReason, rejectUnrequestedOfficeRegisterPiece, recommendFashionDeck, rejectForUnsuitableDateNight, rejectUnpolishedDateNightLook, rejectQuietSmartLeisureLayer, rejectPolishedContextMismatch, singleCurrencyBonus, trainerFootwearDescriptor, refineQuietOfficeConcept, quietLuxuryHoodieReason, quietLuxuryBasicTeePenaltyForLook, namedCardiganBriefMismatch, rejectUnrequestedRivieraPiece, extremeUnrequestedCatalogPriceReason, observedPriceComparison, photographicPaletteEvidence, eligibleCatalogFourItemPhotoCandidate } from './fashion_deck.mjs';
import { devLookFeasibility, sourceHash } from './catalog_adapter.mjs';
import { shortlistRetrievalDeck } from './prototype.mjs';
import { feedbackTasteModel } from './feedback_taste.mjs';

function garment(id, name, macroCategory, subtype, extra = {}) {
  return { id, name, macroCategory, subtype, isShopItem: true, currency: 'UZS', price: 250000,
    imageUrl: 'https://catalog.example/image/' + id + '.jpg', shopUrl: 'https://catalog.example/' + id, ...extra };
}
const products = [
  ...['white', 'navy', 'cream', 'grey', 'beige'].map((color) => garment('shirt-' + color, color + ' cotton shirt', 'top', 'shirt')),
  ...['grey', 'navy', 'black', 'brown', 'charcoal'].map((color) => garment('trouser-' + color, color + ' tailored suit trousers', 'bottom', 'tailored-trouser')),
  ...['brown', 'black', 'tan', 'burgundy', 'navy'].map((color) => garment('derby-' + color, color + ' leather derby shoes', 'shoes', 'derby')),
  ...['grey', 'navy', 'black', 'brown'].map((color) => garment('blazer-' + color, color + ' wool blazer', 'outerwear', 'blazer')),
  garment('snow-parka', 'Padded neon red snow parka', 'outerwear', 'jacket'),
  garment('training-shoe', 'Neon yellow technical running sneakers', 'shoes', 'sneaker'),
];
const refs = [{
  id: 'rt_001', referenceId: 'rt_001', name: 'Shirt and trousers',
  roles: { top: ['shirt'], outerwear: ['blazer'], bottom: ['tailored-trouser'], shoes: ['derby'] },
  layerPolicy: 'optional', palette: ['navy', 'white', 'brown', 'grey'],
  garmentNotes: { top: 'white shirt', bottom: 'grey trousers', shoes: 'brown leather derby' },
}];
const base = {
  catalog: products, referenceBriefs: refs, hardGate: async () => ({ ok: true }),
  priceToBudgetCurrency: (item, currency) => item.currency === currency ? item.price : NaN,
  request: { sourceMode: 'catalog', style: 'classic', occasion: 'Work', weather: { temp: 28 },
    optionalLayer: true, referenceId: 'rt_001', budget: { amount: 750000, currency: 'UZS' },
    preferences: { avoidColors: ['black'] }, requiredIds: ['shirt-white'] },
};

test('live Classic Work rejects a terry resort shirt and guru-collar statement jacket before NVIDIA', () => {
  const office = {sourceMode:'catalog',style:'classic',occasion:'Work',request:'polished office tailoring'};
  const resort = garment('yellow-terry','Yellow Terry Towelling Resort Shirt','top','shirt');
  const jacket = garment('guru-jacket','Icon guru-collar wool-blend jacket with off-centre fastening','outerwear','jacket');
  assert.equal(rejectUnrequestedOfficeRegisterPiece(resort,office),'unrequested_resort_top_in_polished_office');
  assert.equal(rejectUnrequestedOfficeRegisterPiece(jacket,office),'unrequested_statement_jacket_in_classic_office');
  // Preserve appropriate garments, weekend freedom and direct user intent.
  for (const item of [garment('blue-shirt','Blue Cutaway Cotton Shirt','top','dress-shirt'),
    garment('blue-blazer','Navy Single-Breasted Wool Blazer','outerwear','blazer'),
    garment('brown-knit','Fine Merino Wool Polo','top','polo')])
    assert.equal(rejectUnrequestedOfficeRegisterPiece(item,office),null);
  assert.equal(rejectUnrequestedOfficeRegisterPiece(resort,{...office,occasion:'Weekend'}),null);
  assert.equal(rejectUnrequestedOfficeRegisterPiece(jacket,{...office,style:'old_money',occasion:'Weekend'}),null);
  assert.equal(rejectUnrequestedOfficeRegisterPiece(resort,{...office,sourceMode:'wardrobe'}),null);
  assert.equal(rejectUnrequestedOfficeRegisterPiece(resort,{...office,request:'Please use my yellow terry resort shirt'}),null);
  assert.equal(rejectUnrequestedOfficeRegisterPiece(jacket,{...office,request:'Wear my asymmetric statement jacket'}),null);
  assert.equal(rejectUnrequestedOfficeRegisterPiece(garment('unknown','Item 123','top','shirt'),office),null);
});

test('workout catalog admission rejects real-world polo, jeans, and casual jackets before ranking',()=>{
  const context={occasion:'Workout',style:'sport'};
  const truth=(name,macroCategory)=>workoutItemTruthReason({id:'x',name,macroCategory},context);
  assert.equal(truth('Rust Linen Polo Shirt','top'),'non_workout_top');
  assert.equal(truth('regular fit knit polo in viscose mix','top'),'non_workout_top');
  assert.equal(truth('Sea Green Ribbed T-Shirt','top'),'unverified_workout_top');
  assert.equal(truth('The Athletic 4-Way Stretch Organic Jean | Uniform','bottom'),'non_workout_bottom');
  assert.equal(truth('The Performance Chino | Uniform','bottom'),'non_workout_bottom');
  assert.equal(truth('Full zip jacket with pockets','outerwear'),'unverified_workout_layer');
  assert.equal(truth('BASIC COTTON TRAINING T-SHIRT','top'),null);
  assert.equal(truth('TECHNICAL TRAINING T-SHIRT','top'),null);
  assert.equal(truth('Regular-Fit Tapered Sports Joggers with DryMove','bottom'),null);
  assert.equal(truth('SLIM FIT JOGGER WAIST TROUSERS','bottom'),null);
  assert.equal(truth('RUNNING TRAINERS','shoes'),null);
  assert.equal(truth('TRAINING TRAINERS','shoes'),null);
  assert.equal(truth('RETRO STYLE TRAINERS','shoes'),'unverified_workout_footwear');
  assert.equal(workoutItemTruthReason({name:'Rust Linen Polo Shirt',macroCategory:'top'},
    {occasion:'Casual',style:'streetwear'}),null,'do not alter non-workout styling');
});

test('Old Money / Casual avoids surprise resort shorts and terry shirts when weather is unknown',()=>{
  const context={sourceMode:'catalog',style:'old_money',occasion:'Casual',request:'Old Money Casual',weather:{}};
  const shorts=garment('e','The 7-inch Slim Fit Short','bottom','shorts');
  const terry=garment('t','Blue Turquoise Terry T-Shirt','top','t-shirt');
  const culotte=garment('zara-new-06091253800-f1',
    'Pleated Relaxed Fit Culotte Trousers','bottom','tailored-trouser');
  const chino=garment('b','Stone Regular Fit Chino','bottom','chino');
  const knit=garment('k','Merino Cotton Polo','top','polo');
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'shorts'},context,shorts),'unknown_weather_unrequested_short_bottom');
  assert.equal(rejectUnrequestedRivieraPiece({slot:'top',subtype:'t-shirt'},context,terry),'unknown_weather_resort_terry_top');
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'tailored-trouser'},context,culotte),
    'unknown_weather_unrequested_short_bottom',
    'a Zara culotte was shown as shorts on actual Old Money / Casual iOS');
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'tailored-trouser'},
    {...context,request:'summer culottes'},culotte),null);
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'chino'},context,chino),null);
  assert.equal(rejectUnrequestedRivieraPiece({slot:'top',subtype:'polo'},context,knit),null);
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'shorts'},{...context,weather:{temp:28}},shorts),null);
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'shorts'},{...context,request:'Old Money summer shorts'},shorts),null);
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'shorts'},{...context,sourceMode:'wardrobe'},shorts),null);
  assert.equal(rejectUnrequestedRivieraPiece({slot:'bottom',subtype:'shorts'},{...context,style:'casual'},shorts),null);
});

test('Old Money catalog excludes generic hoodies while respecting the owner or an explicit hoodie request', () => {
  const hoodie=garment('zara-hoodie','Classic Wool-Blend Knit Hoodie','outerwear','hoodie');
  const cardigan=garment('genuine-cardigan','Merino Wool Button Cardigan','outerwear','cardigan');
  const scuba=garment('hm-1304459001','Loose-Fit Scuba Hooded Jacket','outerwear','jacket');
  const woolJacket=garment('normal-tailoring','Soft Wool Unstructured Jacket','outerwear','jacket');
  const context={sourceMode:'catalog',style:'old_money',occasion:'Casual',request:''};
  assert.equal(quietLuxuryHoodieReason(hoodie,{subtype:'hoodie'},context),'quiet_luxury_hoodie_mismatch');
  assert.equal(quietLuxuryHoodieReason(cardigan,{subtype:'cardigan'},context),null);
  assert.equal(quietLuxuryHoodieReason(scuba,{subtype:'jacket'},context),'quiet_luxury_hoodie_mismatch',
    'actual H&M Scuba Hooded Jacket must not pass Old Money / Casual via a jacket subtype');
  assert.equal(quietLuxuryHoodieReason(woolJacket,{subtype:'jacket'},context),null);
  assert.equal(quietLuxuryHoodieReason(scuba,{subtype:'jacket'}, {...context,request:'I specifically want a scuba jacket'}),null);
  assert.equal(quietLuxuryHoodieReason(scuba,{subtype:'jacket'}, {...context,request:'I want a hooded jacket'}),null);
  assert.equal(quietLuxuryHoodieReason(scuba,{subtype:'jacket'}, {...context,sourceMode:'wardrobe'}),null);
  assert.equal(quietLuxuryHoodieReason(scuba,{subtype:'jacket'}, {...context,style:'casual'}),null);
  assert.equal(quietLuxuryHoodieReason(hoodie,{subtype:'hoodie'}, {...context,request:'I want a hoodie'}),null);
  assert.equal(quietLuxuryHoodieReason(hoodie,{subtype:'hoodie'}, {...context,sourceMode:'wardrobe'}),null);
  assert.equal(quietLuxuryHoodieReason(hoodie,{subtype:'hoodie'}, {...context,style:'streetwear'}),null);
});
test('real H&M hooded jacket is never admitted to Old Money catalog finalists',async()=>{
  const scuba=garment('hm-1304459001','Loose-Fit Scuba Hooded Jacket','outerwear','jacket',
    {currency:'USD',price:49.99,brand:'H&M'});
  const deck=await recommendFashionDeck({
    ...base,catalog:[...products,scuba],referenceBriefs:[],
    request:{sourceMode:'catalog',style:'old_money',occasion:'Casual',
      weather:{},optionalLayer:true,preferences:{},requiredIds:[]},
  });
  assert.ok(deck.outfits.length>0,'other tailored catalog garments remain eligible');
  assert.ok(deck.outfits.every(look=>look.items.every(item=>item.id!==scuba.id)),
    'no ranked look or editorial variant can reintroduce the hooded scuba product');
});

test('Old Money / Casual gently favors refined tops over generic tees without excluding them',()=>{
  const context={sourceMode:'catalog',style:'old_money',occasion:'Casual',request:'Old Money Casual'};
  const baseTee=garment('md-uz-61870411','100% cotton short sleeve T-shirt','top','t-shirt');
  const knit=garment('md-uz-61735938','100% cotton short sleeve knit sweater','top','sweater');
  const blazer=garment('tailored','Soft Wool Blazer','outerwear','blazer');
  assert.equal(quietLuxuryBasicTeePenaltyForLook([baseTee],context),0.065);
  assert.equal(quietLuxuryBasicTeePenaltyForLook([baseTee,blazer],context),0.025);
  assert.equal(quietLuxuryBasicTeePenaltyForLook([knit],context),0);
  assert.equal(quietLuxuryBasicTeePenaltyForLook([baseTee],{...context,request:'Old Money cotton T-shirt'}),0);
  assert.equal(quietLuxuryBasicTeePenaltyForLook([baseTee],{...context,sourceMode:'wardrobe'}),0);
  assert.equal(quietLuxuryBasicTeePenaltyForLook([baseTee],{...context,style:'casual'}),0);
  assert.equal(quietLuxuryBasicTeePenaltyForLook([baseTee],{...context,occasion:'Work',request:'Office'}),0);
});

test('named Cardigan direction cannot silently become a hooded knit outfit', () => {
  const context={sourceMode:'catalog',style:'old_money',occasion:'Casual'};
  const brief={name:'Burgundy preppy cardigan',roles:{outerwear:['cardigan']}};
  assert.equal(namedCardiganBriefMismatch([garment('h','Classic Wool-Blend Knit Hoodie','outerwear','hoodie')],brief,context),true);
  assert.equal(namedCardiganBriefMismatch([garment('c','Merino Button Cardigan','outerwear','cardigan')],brief,context),false);
  assert.equal(namedCardiganBriefMismatch([],brief,context),true);
  assert.equal(namedCardiganBriefMismatch([],brief,context,['pinned-owned']),false);
  assert.equal(namedCardiganBriefMismatch([],brief,{...context,sourceMode:'wardrobe'}),false);
});

test('subzero catalog outfits cannot treat a down vest as a protective coat', () => {
  const vest = garment('winter-vest', 'Water Repellent Down Vest', 'outerwear', 'jacket');
  const cold = { sourceMode: 'catalog', weather: { temp: -5 } };
  assert.equal(freezingCatalogVestReason(vest, cold), 'freezing_requires_sleeved_outerwear');
  assert.equal(freezingCatalogVestReason(garment('gilet', 'Quilted Gilet', 'outerwear', 'jacket'), cold),
    'freezing_requires_sleeved_outerwear');
  assert.equal(freezingCatalogVestReason(garment('parka', 'Insulated Winter Parka', 'outerwear', 'jacket'), cold), null);
  assert.equal(freezingCatalogVestReason(vest, { ...cold, weather: { temp: 16 } }), null);
  assert.equal(freezingCatalogVestReason(vest, { ...cold, sourceMode: 'wardrobe' }), null);
  assert.equal(freezingCatalogVestReason(vest, { ...cold, sourceMode: 'mixed' }), null);
});

test('cold-weather classic office prioritizes winter coats/boots strictly, and falls back honestly when catalog lacks winter gear',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',weather:{temp:-2,condition:'snow'},optionalLayer:true};
  const winterCatalog=[
    ...products.filter(p=>['top','bottom','shoes','outerwear'].includes(p.macroCategory)),
    garment('winter-coat-1','Charcoal Insulated Wool Overcoat','outerwear','coat','charcoal'),
    garment('winter-coat-2','Navy Quilted Down Parka','outerwear','coat','navy'),
    garment('winter-coat-3','Camel Heavy Wool Topcoat','outerwear','coat','beige'),
    garment('winter-boot-1','Black Leather Chelsea Winter Boots','shoes','boot','black'),
    garment('winter-boot-2','Brown Suede Insulated Chelsea Boots','shoes','boot','brown'),
    garment('winter-boot-3','Dark Brown Leather Winter Boots','shoes','boot','brown'),
  ];
  const strict=await recommendFashionDeck({ ...base, request, catalog:winterCatalog,
    referenceBriefs:[],hardGate:async()=>({ok:true}) });
  assert.equal(strict.status,'complete');
  assert.equal(strict.diagnostics.bestMatchFallback,undefined);
  assert.ok(strict.outfits.every(o=>
    o.items.some(i=>/\b(?:puffer|parka|insulated|overcoat|topcoat|quilted)\b/i.test(i.name)) &&
    o.items.some(i=>/\b(?:boot|chelsea|winter)\b/i.test(i.name))),
    'when winter coats & boots exist, strict Tier 0 must choose them exclusively');

  const noWinterCatalog=[
    ...products.filter(p=>['top','bottom','shoes','outerwear'].includes(p.macroCategory)),
  ];
  const fallback=await recommendFashionDeck({ ...base, request, catalog:noWinterCatalog,
    referenceBriefs:[],hardGate:async()=>({ok:true}) });
  assert.ok(fallback.outfits.length >= 1,
    'when inventory lacks coats/boots entirely, progressive best-match fallback returns best available real outfits');
  assert.equal(fallback.diagnostics.bestMatchFallback, true);
  assert.ok(fallback.diagnostics.relaxedConstraints.includes('climate_gates'));
});

test('Old Money Work retrieves office-clean roles before the hosted critic, without weakening casual use', () => {
  const ivy = {
    id:'refined-ivy', slots:[['dress-shirt','shirt'],['blazer','cardigan'],['chino','tailored-trouser'],['loafer','derby']],
  };
  const work = refineQuietOfficeConcept(ivy,{sourceMode:'catalog',style:'old_money',occasion:'Work'});
  assert.deepEqual(work.slots[0], ['dress-shirt']);
  assert.deepEqual(work.slots[3], ['loafer','derby']);
  assert.equal(ivy.slots[0].length,2, 'shared original concept is immutable');
  assert.equal(refineQuietOfficeConcept(ivy,{sourceMode:'catalog',style:'old_money',occasion:'Weekend'}),ivy);
  assert.equal(refineQuietOfficeConcept(ivy,{sourceMode:'catalog',style:'classic',occasion:'Work'}),ivy);
  assert.equal(refineQuietOfficeConcept(ivy,{sourceMode:'wardrobe',style:'old_money',occasion:'Work'}),ivy);
  assert.equal(refineQuietOfficeConcept(ivy,{sourceMode:'mixed',style:'old_money',occasion:'Work'}),ivy);
  assert.deepEqual(refineQuietOfficeConcept({id:'smart-knit-layering'},
    {sourceMode:'catalog',style:'old_money',occasion:'Business meeting'}).slots[1],['cardigan']);
  assert.deepEqual(refineQuietOfficeConcept({id:'textured-tailoring'},
    {sourceMode:'catalog',style:'old_money',occasion:'Работа'}).slots[0],['dress-shirt','fine-knit']);
});

test('fourth visual candidate unlocks genuinely distinct three-look directions over a close score clone', () => {
  const slots = ['top', 'outerwear', 'bottom', 'shoes'];
  const make = (id, colors, topSubtype = 'shirt') => ({ id,
    items: slots.map((slot, i) => ({ id:`${id}-${slot}`, macroCategory:slot,
      color:colors[i], subtype: i === 0 ? topSubtype : slot === 'outerwear' ? 'blazer' : slot,
      texture: i === 0 && topSubtype === 'fine-knit' ? 'knit' : 'cotton' })),
    fashion: { score:0.89 },
  });
  const current = [
    make('hero',['navy','navy','navy','navy']),
    make('cool',['grey','grey','navy','navy']),
    make('warm',['navy','navy','brown','brown']),
  ];
  const clone = make('high-score-duplicate',['navy','grey','navy','navy']);
  clone.fashion.score=0.92;
  const architectural = make('clean-new-direction',['navy','navy','navy','navy'],'fine-knit');
  architectural.fashion.score=0.88;
  const baseline = visualArchitectureCapacity(current);
  assert.equal(baseline,2);
  assert.equal(visualArchitectureCapacity([...current,clone]),2);
  assert.equal(visualArchitectureCapacity([...current,architectural]),3);
  const candidates = [
    {look:clone,capacityGain:0,difference:0.4},
    {look:architectural,capacityGain:1,difference:0.25},
  ];
  assert.equal(rankVisualChallengerPool(candidates)[0].id,architectural.id);
});

test('visual challenger rank prefers a genuinely unseen main garment after rescue capacity', () => {
  const look=(id,score)=>({id,fashion:{score}});
  const duplicate={look:look('same-top',.94),rescueGain:1,capacityGain:0,unseenTop:0,difference:.4};
  const newTop={look:look('new-top',.89),rescueGain:1,capacityGain:0,unseenTop:1,difference:.2};
  assert.equal(rankVisualChallengerPool([duplicate,newTop])[0],newTop.look);
  const essential={look:look('structural-break',.85),rescueGain:2,capacityGain:0,unseenTop:0,difference:.2};
  assert.equal(rankVisualChallengerPool([newTop,essential])[0],essential.look,
    'ability to make three independent outfits outranks top novelty');
});

test('fourth visual challenger favors safe whole-look quality over extreme novelty', () => {
  const options=[
    {look:{id:'eccentric',fashion:{score:0.74}},difference:0.92},
    {look:{id:'coherent',fashion:{score:0.84}},difference:0.26},
    {look:{id:'balanced',fashion:{score:0.81}},difference:0.51},
    {look:{id:'tie-less-novel',fashion:{score:0.80}},difference:0.15},
    {look:{id:'tie-more-novel',fashion:{score:0.80}},difference:0.38},
  ];
  assert.deepEqual(rankVisualChallengerPool(options).map(x=>x.id),
    ['coherent','balanced','tie-more-novel','tie-less-novel','eccentric']);
  assert.deepEqual(options.map(x=>x.look.id),
    ['eccentric','coherent','balanced','tie-less-novel','tie-more-novel'],
    'sorting must not mutate source shortlist');
});

test('warm work outfits keep the exact anchor, avoid excluded colors and omit the unnecessary layer', async () => {
  const result = await recommendFashionDeck(base);
  assert.equal(result.status, 'complete');
  assert.equal(result.diagnostics.visualVerdict, 'NOT_RUN');
  for (const look of result.outfits) {
    assert.equal(look.items.length, 3);
    assert.ok(look.items.some(({ id }) => id === 'shirt-white'));
    assert.ok(look.items.every(({ id }) => !id.includes('black') && id !== 'training-shoe'));
    assert.ok(look.items.reduce((sum, { price }) => sum + price, 0) <= 750000);
    assert.ok(Number.isFinite(look.fashion.referenceMetadata.slotColorFit));
  }
  assert.ok(new Set(result.outfits.flatMap(({ items }) => items.map(({ id }) => id))).size >= 7);
});

test('summer 32°C work avoids an unnecessary blazer when the weather was explicit',async()=>{
  const request={...base.request,brief:'Three summer old money work outfits without a jacket',weather:{temp:32,condition:'clear'}};
  assert.equal(fashionStylingContext(request).weather.temp,32);
  const result=await recommendFashionDeck({...base,request});
  assert.equal(result.status,'complete');
  assert.equal(result.outfits.length,3);
  assert.ok(result.outfits.every(({items})=>items.length===3 && !items.some(item=>item.macroCategory==='outerwear')),
    'summer season word must not erase the explicit 32°C temperature');
});

test('cold looks retain layers and an infeasible budget never gains a fallback outfit', async () => {
  const request = { ...base.request, weather: { temp: 9 }, budget: { amount: 1000000, currency: 'UZS' } };
  const cold = await recommendFashionDeck({ ...base, request });
  assert.equal(cold.status, 'complete');
  assert.ok(cold.outfits.every(({ items }) => items.length === 4 && items.some(({ id }) => id === 'shirt-white')));
  const impossible = await recommendFashionDeck({ ...base, request: { ...request, budget: { amount: 997500, currency: 'UZS' } } });
  assert.deepEqual(impossible.outfits, []);
});

test('current cached color excludes unpinned avoided items and flags fallback for pinned anchor, while stale profile does not', async () => {
  const item = garment('anchor', 'Cotton shirt', 'top', 'shirt');
  const sourceHash = 'a'.repeat(32);
  const visualFashion = {
    version: 1, imageUrl: item.imageUrl, imageSha256: 'b'.repeat(64), sourceHash, model: 'fixture', revision: 'one',
    attributes: { color: { value: 'black', confidence: .95, margin: .4, evidence: 'image-model' } },
  };
  // Unpinned: fresh cached color 'black' is excluded under avoidColors=['black'].
  const unpinnedFresh = await recommendFashionDeck({
    ...base,
    request: { ...base.request, requiredIds: [] },
    catalog: [...products, { ...item, visualFashion, visualSourceHash: sourceHash }],
  });
  assert.ok(unpinnedFresh.outfits.length > 0);
  assert.ok(unpinnedFresh.outfits.every(({ items }) => items.every(({ id }) => id !== 'anchor')),
    'fresh cached avoided color must exclude an unpinned garment');

  // Pinned: fresh cached color trips strict Tier 0 and rescues the user-pinned anchor via Tier 2;
  // stale profile ignores cached color so strict Tier 0 succeeds directly.
  const request = { ...base.request, requiredIds: ['anchor'] };
  const run = (visualSourceHash) => recommendFashionDeck({
    ...base, request, catalog: [...products, { ...item, visualFashion, visualSourceHash }],
  });
  const freshPinned = await run(sourceHash);
  assert.ok(freshPinned.outfits.length > 0);
  assert.equal(freshPinned.diagnostics.bestMatchFallback, true);
  assert.ok(freshPinned.outfits.every(({ items }) => items.some(({ id }) => id === 'anchor')));
  const stale = await run('c'.repeat(32));
  assert.ok(stale.outfits.length > 0);
  assert.equal(stale.diagnostics.bestMatchFallback, undefined);
  assert.ok(stale.outfits.every(({ items, fashion }) => items.some(({ id }) => id === 'anchor') && fashion.imageSupportedItems === 0));
});

test('denied image review leaves the catalog-ranked deck intact with zero critic calls', async () => {
  const baseline = await recommendFashionDeck(base);
  const result = await recommendFashionDeck({
    ...base, canJudgeOutfit: async () => { throw new Error('grant unavailable'); },
    visualCritic: () => assert.fail('uncleared photos cannot be sent'),
  });
  assert.deepEqual(result.outfits, baseline.outfits);
  assert.equal(result.diagnostics.visualVerdict, 'NOT_RUN');
});


const admittedVisualVerdict = (candidate, overrides = {}) => ({
  candidateId: candidate.id, visualCohesion: 0.9, referenceFidelity: 0.9,
  // Every real NVIDIA verdict now includes a bounded observed hue per image.
  // Derive mock hues from the fixture's explicit garment title rather than
  // allowing missing-photo-color evidence to mask tests about deck selection.
  slotColors:Object.fromEntries(candidate.products.map(product=>[
    product.slot,
    (/\b(white|navy|cream|grey|beige|brown|burgundy|tan|black|charcoal|olive|blue)\b/i
      .exec(String(product.name||''))?.[1]||'cream').toLowerCase(),
  ])),
  styleFit: 0.9, occasionFit: 0.9, formalityFit: 0.9, confidence: 0.9, reject: false,
  evidence: ['shirt and trousers proportion', 'layer/palette balance', 'footwear register'],
  ...overrides,
});

test('real planned AI architectures reach visual evaluation before house challengers fill the eight-call limit', async () => {
  const aiBrief={id:'ai-director-1',name:'Cream Merino Contemporary',
    generatedBy:'s6-creative-director-v1',palette:['cream','brown','beige'],silhouette:'balanced',
    artDirection:'Combine fine cream knit with a soft long camel wool layer, a gentle cotton leg silhouette, and grounded leather shoes to compose original textural evening ease.',
    layerPolicy:'required',roles:{top:['fine-knit'],outerwear:['coat'],bottom:['chino'],shoes:['loafer']}};
  const extra=[
    garment('ai-knit','Cream Fine Merino Knit','top','fine-knit',{color:'cream'}),
    garment('ai-coat','Camel Wool Overcoat','outerwear','coat',{color:'brown'}),
    garment('ai-chino','Beige Tailored Chino','bottom','chino',{color:'beige'}),
    garment('ai-loafer','Brown Suede Penny Loafers','shoes','loafer',{color:'brown'}),
  ];
  let judged=[],artistAtFinalEditor=null;
  const result=await recommendFashionDeck({
    ...base, catalog:[...products,...extra], aiCreativeBriefs:[aiBrief],referenceBriefs:[],
    request:{sourceMode:'catalog',style:'old_money',occasion:'Weekend',
      weather:{temp:17},optionalLayer:true,budget:{amount:1500000,currency:'UZS'},
      preferences:{},requiredIds:[]},
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    visualCritic:async candidates=>{judged=candidates;return candidates.map(x=>admittedVisualVerdict(x));},
    selectPhotoApprovedPortfolio:async({creativePlans})=>{
      artistAtFinalEditor=creativePlans;
      return {status:'unavailable'};
    },
  });
  assert.ok(Array.isArray(artistAtFinalEditor));
  assert.equal(artistAtFinalEditor[0].id,'ai-director-1');
  assert.equal(artistAtFinalEditor[0].artDirection,aiBrief.artDirection,
    'the actual source-grounded artistic story must reach the FINAL photo-collection editor, not just the first SKU scorer');
  assert.equal(result.diagnostics.aiCreativeDirectorBriefs,1);
  assert.ok(result.diagnostics.aiCreativeDirectorEligible>0,'real role match creates a feasible AI outfit');
  // The hosted critic only receives product photos/names, not trusted
  // internal plan provenance, which is recorded in server diagnostics.
  assert.ok(result.diagnostics.distinctLayerArchitectures >= 1);
  assert.ok(result.diagnostics.visualReviewCoverage.aiCreativeDirectorJudged>0,
    'validated AI plans must not disappear before whole-look visual review');
  assert.ok(judged.some(look=>look.products.some(it=>it.id==='ai-knit')),
    'actual AI-plan merchant photos are included in the critic batch');
  assert.ok(judged.length<=8,'still bounded by hosted visual model cap');
  for(const look of result.outfits)assert.ok(look.items.every(it=>it.isShopItem));
});

test('all THREE viable original artistic briefs get a genuine source-photo jury opportunity, never a two-plan artificial cap',async()=>{
  const families=[
    {title:'Tactile creative evening',palette:['cream','brown'],
      parts:[['fine-knit','Cream Open Knit'],['coat','Brown Wool Coat'],
        ['chino','Stone Cotton Chino'],['loafer','Brown Leather Loafer']]},
    {title:'Sculptural modern tailoring',palette:['navy','grey'],
      parts:[['dress-shirt','Blue Dress Shirt'],['blazer','Navy Linen Blazer'],
        ['pleated-trouser','Grey Pleated Trouser'],['oxford','Oxford Shoe']]},
    {title:'Expressive texture and relaxation',palette:['olive','beige'],
      parts:[['shirt','Cream Cotton Shirt'],['blazer','Olive Natural Wool Blazer'],
        ['tailored-trouser','Stone Tailored Wool Trousers'],['derby','Leather City Derby']]},
  ];
  const slots=['top','outerwear','bottom','shoes'];
  const all=families.flatMap((family,i)=>family.parts.map(([kind,name],j)=>
    garment('three-director-'+i+'-'+j,name,slots[j],kind,{
      color:family.palette[j%family.palette.length]})));
  const plans=families.map((family,i)=>({
    id:'ai-director-'+(i+1),generatedBy:'s6-creative-director-v1',
    name:family.title,palette:family.palette,silhouette:'relaxed',
    artDirection:'Balance natural garment length, material contrast, texture and footwear character to make an independent real four-item artistic scene that honors the wearer and the occasion.',
    layerPolicy:'required',roles:Object.fromEntries(slots.map((slot,j)=>[
      slot,[family.parts[j][0]]])),
  }));
  let photoCandidates=[];
  const r=await recommendFashionDeck({...base,
    catalog:[...all,...products],aiCreativeBriefs:plans,referenceBriefs:[],
    request:{sourceMode:'catalog',style:'old_money',occasion:'Casual',
      weather:{temp:19},optionalLayer:false,preferences:{},requiredIds:[],
      budget:{amount:6000000,currency:'UZS'}},
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async candidates=>{
      photoCandidates=candidates;
      return candidates.map(x=>admittedVisualVerdict(x));
    },
  });
  assert.ok(photoCandidates.length>=3);
  const ids=new Set(photoCandidates.map(x=>x.id));
  assert.ok([...ids].length<=8,'all three must fit inside existing photo-usage cap');
  assert.deepEqual(r.diagnostics.aiCreativePlansEligible,[1,2,3]);
  assert.deepEqual(r.diagnostics.visualReviewCoverage.aiCreativePlansJudged,[1,2,3],
    'all THREE separately source-admitted original fashion directions are offered to the paid photo critic; the critic still controls which deserve display');
  assert.equal(r.diagnostics.aiCreativeDirectorBriefs,3);
  assert.ok(r.outfits.every(x=>x.items.length===4&&x.items.every(it=>it.isShopItem)));
  assert.equal(r.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
});

test('cloud full-deck review judges every authorized displayed card in one bounded batch', async () => {
  const baseline = await recommendFashionDeck(base);
  let reviewCalls = 0, reviewed = [];
  const result = await recommendFashionDeck({
    ...base, visualDeckReview: true, canJudgeOutfit: async () => true,
    visualCritic: async (candidates) => {
      reviewCalls++;
      reviewed = candidates;
      return candidates.map(candidate => admittedVisualVerdict(candidate));
    },
  });
  assert.equal(reviewCalls, 1);
  assert.ok(reviewed.length >= baseline.outfits.length && reviewed.length <= 8);
  assert.ok(baseline.outfits.every(({ id }) => reviewed.some(candidate => candidate.id === id)));
  assert.equal(result.diagnostics.visualVerdict, 'JUDGED');
  assert.equal(result.diagnostics.visualReviewCoverage.mode, 'displayed_deck');
  assert.equal(result.diagnostics.visualReviewCoverage.attempted, reviewed.length);
  assert.equal(result.diagnostics.visualReviewCoverage.valid, reviewed.length);
  assert.ok(result.outfits.some(look => Array.isArray(look.visualEvidence)));
  assert.ok(result.outfits.every(look =>
    look.items.every(item => item.price === 250000) &&
    look.items.some(item => item.id === 'shirt-white')));
});

test('cloud inference-budget six protects latency/cost without displaying unreviewed looks', async () => {
  let calls=0,judged=[];
  const result=await recommendFashionDeck({
    ...base, visualDeckReview:true,visualCandidateLimit:6,
    canJudgeOutfit:async()=>true,
    visualCritic:async candidates=>{calls++;judged=candidates;
      return candidates.map(candidate=>admittedVisualVerdict(candidate));},
  });
  assert.equal(calls,1);
  assert.ok(judged.length>=3 && judged.length<=6);
  assert.equal(result.diagnostics.visualReviewCoverage.inferenceCandidateCap,6);
  assert.equal(result.diagnostics.visualReviewCoverage.attempted,judged.length);
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
  assert.ok(result.outfits.every(look=>Array.isArray(look.visualEvidence)));
  assert.ok(result.outfits.every(look=>judged.some(c=>c.id===look.id)));
});

test('cloud full-deck review does not send any item from denied image hosts', async () => {
  const baseline = await recommendFashionDeck(base);
  const authorizedId = baseline.outfits[1].id;
  let reviewed = [];
  const result = await recommendFashionDeck({
    ...base, visualDeckReview: true,
    canJudgeOutfit: async (look) => look.id === authorizedId,
    visualCritic: async (candidates) => {
      reviewed = candidates;
      return candidates.map(candidate => admittedVisualVerdict(candidate));
    },
  });
  assert.deepEqual(reviewed.map(c => c.id), [authorizedId]);
  assert.equal(result.diagnostics.visualReviewCoverage.attempted, 1);
  assert.equal(result.diagnostics.visualReviewCoverage.valid, 1);
  assert.equal(result.outfits.length, 1, 'one verified look must not acquire two unreviewed companions');
  assert.equal(result.status, 'partial');
  assert.deepEqual(result.outfits.map(look => look.id), [authorizedId]);
  assert.ok(result.outfits.every(look => Array.isArray(look.visualEvidence)));
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence, 1);
});

test('cloud full-deck veto removes a rejected secondary look without laundering visual evidence', async () => {
  const baseline = await recommendFashionDeck(base);
  const badId = baseline.outfits[1].id;
  const result = await recommendFashionDeck({
    ...base, visualDeckReview: true, canJudgeOutfit: async () => true,
    visualCritic: async (candidates) => candidates.map(candidate => admittedVisualVerdict(
      candidate, candidate.id === badId ? { reject: true, visualCohesion: 0.2 } : {},
    )),
  });
  assert.ok(result.diagnostics.visualReviewCoverage.rejected >= 1);
  assert.ok(result.outfits.every(look => look.id !== badId));
  assert.ok(result.outfits.every(look => !look.visualEvidence ||
    !result.diagnostics.visualReviewCoverage.rejectedCandidateIds?.includes(look.id)));
  assert.ok(result.outfits.every(look => look.items.some(item => item.id === 'shirt-white')));
});

test('visual-first selection is controlled by the complete MODEL-APPROVED deck, not the original lead', async () => {
  const initial = await recommendFashionDeck(base);
  let candidateIds = [];
  const result = await recommendFashionDeck({
    ...base, visualDeckReview: true, canJudgeOutfit: async () => true,
    visualCritic: async (candidates) => {
      candidateIds = candidates.map(x => x.id);
      return candidates.map((candidate, index) =>
        admittedVisualVerdict(candidate, {
          visualCohesion: index === 0 ? 0.74 : 0.98,
          referenceFidelity: index === 0 ? 0.74 : 0.98,
          styleFit: index === 0 ? 0.74 : 0.98,
          occasionFit: index === 0 ? 0.74 : 0.98,
          formalityFit: index === 0 ? 0.74 : 0.98,
        }));
    },
  });
  assert.ok(candidateIds.length >= 3 && candidateIds.length <= 8);
  assert.equal(result.status, 'complete');
  assert.notEqual(result.outfits[0].id, initial.outfits[0].id,
    'the model must be able to change which outfit is displayed first');
  assert.equal(result.outfits.length, 3);
  assert.ok(result.outfits.every(look => Array.isArray(look.visualEvidence)));
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence, 3);
  assert.ok(result.outfits.every(look => look.items.some(item => item.id === 'shirt-white')));
});

test('six authorized challengers rescue full deck after one timeout and two quality vetoes', async () => {
  let sent=[];
  const result=await recommendFashionDeck({
    ...base, request:{ sourceMode:'catalog', style:'classic', occasion:'Work',
      weather:{ temp:20 }, optionalLayer:true },
    referenceBriefs:[],visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async(batch)=>{
      sent=batch;
      // Mimics the observed NVIDIA outcome: one unknown/timed out plus
      // other rejected candidates. Only actual model-approved looks may show.
      return batch.slice(0,5).map((candidate,i)=>admittedVisualVerdict(candidate,
        i===1||i===3?{reject:true,visualCohesion:0.2}:{}));
    },
  });
  assert.ok(sent.length>=5, 'challenger pool must exceed the old four-call cap');
  assert.ok(sent.length<=8);
  // The mock approves three outfits, but some reuse the same actual SKU.
  // This is no longer a valid three-outfit personal-stylist result. An
  // honest partial result beats recycling a cardigan to make three cards.
  assert.equal(result.status,'partial');
  assert.equal(result.outfits.length,2);
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence,2);
  for(let i=0;i<result.outfits.length;i++)for(let j=i+1;j<result.outfits.length;j++){
    const ids=new Set(result.outfits[i].items.map(item=>item.id));
    assert.ok(result.outfits[j].items.every(item=>!ids.has(item.id)));
  }
  assert.ok(result.outfits.every(look=>Array.isArray(look.visualEvidence)));
  const rejected=new Set([sent[1].id,sent[3].id,sent[5]?.id]);
  assert.ok(result.outfits.every(look=>!rejected.has(look.id)));
});

test('rescue triple count rewards independent fallback directions, not near-duplicate SKUs', () => {
  const make=(id, top, bottom, shoes) => ({id, items:[
    garment(`${id}-top`, top+' shirt','top','shirt'),
    garment(`${id}-bottom`,bottom+' trousers','bottom','trouser'),
    garment(`${id}-shoes`,shoes+' derby','shoes','derby'),
  ]});
  const deck=[make('a','white','black','brown'),make('b','navy','grey','black'),make('c','cream','brown','tan')];
  assert.equal(visualRescueTripleCount(deck),1);
  const redundant=make('redundant','white','black','brown');
  const spare=make('spare','beige','navy','burgundy');
  const strong=visualRescueTripleCount([...deck,spare]);
  assert.ok(strong>visualRescueTripleCount([...deck,redundant]));
  assert.ok(strong>=2);
  assert.equal(rankVisualChallengerPool([
    {look:redundant,capacityGain:0,rescueGain:0,difference:0.4},
    {look:spare,capacityGain:0,rescueGain:strong-1,difference:0.2},
  ])[0],spare);
});

test('staging may disclose a third unreviewed but hard-admitted look without laundering NVIDIA rejection', async () => {
  const audited = [];
  const result = await recommendFashionDeck({
    ...base,
    request:{ sourceMode:'catalog', style:'classic', occasion:'Work',weather:{temp:20},optionalLayer:true },
    referenceBriefs:[], visualDeckReview:true, allowUnreviewedVisualFill:true,
    canJudgeOutfit:async()=>true,
    visualCritic:async(batch) => {
      audited.push(...batch.map(x=>x.id));
      return batch.slice(0,2).map(x=>admittedVisualVerdict(x));
    },
  });
  assert.equal(result.status,'complete', 'one honest unreviewed alternative can restore three usable cards');
  assert.equal(result.outfits.length,3);
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence,2);
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,1);
  assert.equal(result.diagnostics.visualReviewCoverage.fallbackUnreviewed,true);
  assert.equal(result.outfits.filter(x=>Array.isArray(x.visualEvidence)).length,2);
  const fallback=result.outfits.find(x=>!Array.isArray(x.visualEvidence));
  assert.ok(fallback && !audited.includes(fallback.id),
    'never show a rejected or timed-out NVIDIA candidate as deterministic filler');
  assert.ok(result.outfits.every(x=>x.items.every(i=>i.price===250000)));
});

test('the third unreviewed canary look needs decodable merchant photos or stays partial',async()=>{
  const skipped=[];
  const result=await recommendFashionDeck({
    ...base,
    request:{sourceMode:'catalog',style:'classic',occasion:'Work',weather:{temp:20},optionalLayer:true},
    referenceBriefs:[],visualDeckReview:true,allowUnreviewedVisualFill:true,
    canJudgeOutfit:async()=>true,
    // Simulates a source-admitted product with an actual 403 or invalid bytes.
    canDisplayOutfit:async(look)=>{skipped.push(look.id);return false;},
    visualCritic:async(batch)=>batch.slice(0,2).map(x=>admittedVisualVerdict(x)),
  });
  assert.ok(skipped.length>0,'real photo preflight must run before an unjudged third card');
  assert.equal(result.status,'partial');
  assert.equal(result.outfits.length,2);
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence,2);
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
  assert.ok(result.outfits.every(x=>Array.isArray(x.visualEvidence)));
});

test('two visually approved looks produce a truthful partial result, no unreviewed third', async () => {
  let candidates = [];
  const result = await recommendFashionDeck({
    ...base, visualDeckReview: true, canJudgeOutfit: async () => true,
    visualCritic: async (batch) => {
      candidates = batch;
      return batch.map((candidate, i) => admittedVisualVerdict(candidate,
        i < 2 ? {} : { visualCohesion: 0.2, referenceFidelity: 0.2,
          styleFit: 0.2, occasionFit: 0.2, formalityFit: 0.2, reject: false }));
    },
  });
  assert.ok(candidates.length >= 3);
  assert.equal(result.status, 'partial');
  assert.equal(result.outfits.length, 2);
  assert.deepEqual(new Set(result.outfits.map(look => look.id)),
    new Set(candidates.slice(0, 2).map(candidate => candidate.id)));
  assert.equal(result.diagnostics.visualReviewCoverage.approved, 2);
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence, 2);
  assert.ok(result.outfits.every(look => look.items.every(item => item.price > 0)));
});

test('cloud whole-deck review records occasion_mismatch honestly (0 approved) and falls back to best available candidates', async () => {
  const testRequest={...base.request,style:'semi_classic',occasion:'Date night',
    weather:{temp:17},sourceMode:'catalog',referenceId:undefined,
    requiredIds:[],budget:{amount:1800000,currency:'UZS'}};
  const result=await recommendFashionDeck({
    ...base, request:testRequest,referenceBriefs:[],visualDeckReview:true,
    canJudgeOutfit:async()=>true,allowUnreviewedVisualFill:false,
    visualCritic:async batch=>batch.map(candidate=>admittedVisualVerdict(candidate, {
      visualCohesion:.97,styleFit:.97,occasionFit:.55,formalityFit:.97,
      confidence:.97,referenceFidelity:.97,
    })),
  });
  assert.ok(result.outfits.length >= 1, 'zero-approval critique must fall back to best available real candidates');
  assert.equal(result.diagnostics.visualReviewCoverage.approved,0);
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence,0);
  assert.equal(result.diagnostics.bestMatchFallback,true);
  assert.equal(result.diagnostics.visualQualityFallback,true);
  assert.ok(result.diagnostics.visualQualityDecisions.some(x=>x.reason==='occasion_mismatch'));
  assert.ok(result.outfits.every(look => !Array.isArray(look.visualEvidence)),
    'best-match fallback looks must never pretend to be strictly visually approved');
});

test('valid visual verdicts rejecting every finalist return best available candidates honestly with 0 approvals', async () => {
  const result = await recommendFashionDeck({
    ...base, visualDeckReview: true, canJudgeOutfit: async () => true,
    visualCritic: async candidates => candidates.map(candidate =>
      admittedVisualVerdict(candidate, {
        visualCohesion: 0.15, referenceFidelity: 0.15, styleFit: 0.15,
        occasionFit: 0.15, formalityFit: 0.15, confidence: 0.95,
      })),
  });
  assert.ok(result.outfits.length >= 1);
  assert.equal(result.diagnostics.visualVerdict, 'JUDGED');
  assert.equal(result.diagnostics.visualReviewCoverage.approved, 0);
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence, 0);
  assert.equal(result.diagnostics.bestMatchFallback, true);
  assert.equal(result.diagnostics.visualQualityFallback, true);
});

test('invalid or timed-out visual verdicts never claim review and keep deterministic fallback explicit', async () => {
  const baseline = await recommendFashionDeck(base);
  const result = await recommendFashionDeck({
    ...base, visualDeckReview: true, canJudgeOutfit: async () => true,
    visualCritic: async () => [],
  });
  assert.equal(result.status, baseline.status);
  assert.deepEqual(result.outfits, baseline.outfits);
  assert.equal(result.diagnostics.visualVerdict, 'ABSTAINED');
  assert.equal(result.diagnostics.visualReviewCoverage.fallbackUnreviewed, true);
  assert.equal(result.diagnostics.visualReviewCoverage.displayedEvidence, 0);
});

test('authorized close contenders use at most two visual judgments and retain the complete deck', async () => {
  const baseline = await recommendFashionDeck(base);
  let reviewed = [];
  const judged = await recommendFashionDeck({
    ...base, canJudgeOutfit: async () => true,
    visualCritic: async (candidates) => {
      reviewed = candidates;
      return candidates.map(({ id }, index) => ({
        candidateId: id, visualCohesion: index ? .95 : .75, referenceFidelity: index ? .95 : .75,
        styleFit: .9, occasionFit: .9, formalityFit: .9, confidence: .9, reject: false,
        evidence: ['mock top and trouser contrast', 'mock shoe relationship', 'mock reference comparison'],
      }));
    },
  });
  assert.equal(reviewed.length, 2);
  assert.equal(reviewed[0].id, baseline.outfits[0].id);
  assert.equal(judged.outfits[0].id, reviewed[1].id);
  assert.equal(judged.outfits.length, 3);
  assert.equal(judged.outfits.filter(({ visualEvidence }) => visualEvidence).length, 1);
});

test('the lead is visually confirmed alone when no close alternative is admissible', async () => {
  const baseline = await recommendFashionDeck(base);
  let reviewed = [];
  const judged = await recommendFashionDeck({
    ...base,
    // Only the lead is cleared: every alternative is denied, so the
    // near-tie swap cannot run and the bounded single-candidate
    // confirmation must run instead of skipping visual review entirely.
    canJudgeOutfit: async (look) => look.id === baseline.outfits[0].id,
    visualCritic: async (candidates) => {
      reviewed = candidates;
      return candidates.map(({ id }) => ({
        candidateId: id, visualCohesion: .9, referenceFidelity: .9,
        styleFit: .9, occasionFit: .9, formalityFit: .9, confidence: .9, reject: false,
        evidence: ['mock top and trouser contrast', 'mock shoe relationship', 'mock reference comparison'],
      }));
    },
  });
  assert.equal(reviewed.length, 1);
  assert.equal(reviewed[0].id, baseline.outfits[0].id);
  assert.equal(judged.diagnostics.visualVerdict, 'JUDGED');
  assert.deepEqual(judged.outfits.map(({ id }) => id), baseline.outfits.map(({ id }) => id));
  assert.equal(judged.outfits.filter(({ visualEvidence }) => visualEvidence).length, 1);
});


test('the critic judges a deck with no reference brief purely on product images', async () => {
  // No referenceBriefs and no request.referenceId: the visual review must
  // still run (reference-optional staging). The mock mirrors the hosted
  // critic's reference-less verdict shape: no referenceFidelity score, no
  // reference claims, marked referenceless.
  let seenReferenceIds = [], seenCalls = 0;
  const judged = await recommendFashionDeck({
    ...base,
    referenceBriefs: [],
    request: { ...base.request, referenceId: undefined },
    canJudgeOutfit: (look, referenceId) => {
      seenReferenceIds.push(referenceId);
      return true;
    },
    visualCritic: async (candidates) => {
      seenCalls += 1;
      return candidates.map(({ id }) => ({
        candidateId: id, referenceless: true, visualCohesion: .9, styleFit: .9,
        occasionFit: .9, formalityFit: .9, confidence: .9, reject: false,
        evidence: ['mock top and trouser contrast', 'mock shoe relationship', 'mock layer relationship'],
      }));
    },
  });
  assert.equal(seenCalls, 1);
  assert.ok(seenReferenceIds.every((id) => id === null), 'reference-less gate passes null reference id');
  assert.equal(judged.diagnostics.visualVerdict, 'JUDGED');
  assert.equal(judged.outfits.filter(({ visualEvidence }) => visualEvidence).length, 1);
  for (const outfit of judged.outfits) {
    assert.equal(outfit.concept.referenceId, null);
    assert.equal(outfit.fashion.referenceMetadata, null);
  }
  // Honest evidence: no reference claim without a reference asset.
  for (const line of judged.outfits.flatMap(({ visualEvidence }) => visualEvidence || [])) {
    assert.doesNotMatch(line, /\breferences?\b/i);
  }
});

test('an unspecified wedding uses formal composition while a beach wedding or explicit code stays distinct', async () => {
  const request = { ...base.request, occasion: 'Wedding', weather: { temp: 21 }, budget: { amount: 1000000, currency: 'UZS' } };
  assert.equal(fashionStylingContext(request).dressCode, 'formal');
  assert.equal(fashionStylingContext({ ...request, brief: 'A beach wedding' }).dressCode, 'casual');
  assert.equal(fashionStylingContext({ ...request, dressCode: 'smart' }).dressCode, 'smart');
  const result = await recommendFashionDeck({ ...base, request });
  assert.ok(result.outfits.length > 0);
  for (const { items } of result.outfits) {
    assert.ok(items.some(({ id }) => id.startsWith('blazer-')));
    assert.ok(items.some(({ id }) => id.startsWith('derby-')));
    assert.ok(items.every(({ id }) => id !== 'snow-parka' && id !== 'training-shoe'));
  }
});

test('a second tap with exclusions returns different products when alternatives exist', async () => {
  const catalog = [...products,
    garment('blazer-extra-1', 'grey wool blazer', 'outerwear', 'blazer'),
    garment('blazer-extra-2', 'navy wool blazer', 'outerwear', 'blazer'),
    garment('blazer-extra-3', 'black wool blazer', 'outerwear', 'blazer')];
  const request = { ...base.request, requiredIds: [] };
  const first = await recommendFashionDeck({ ...base, catalog, request });
  assert.equal(first.status, 'complete');
  const seen = first.outfits.flatMap(({ items }) => items.map(({ id }) => id));
  assert.ok(seen.length > 0);
  const second = await recommendFashionDeck({ ...base, catalog, request: { ...request, excludedIds: seen } });
  assert.ok(['complete', 'partial'].includes(second.status));
  const again = second.outfits.flatMap(({ items }) => items.map(({ id }) => id));
  assert.ok(again.length > 0);
  assert.deepEqual(again.filter((id) => seen.includes(id)), []);
  assert.equal(second.diagnostics.exclusions.requested, new Set(seen.map(String)).size);
  assert.deepEqual(second.diagnostics.exclusions.relaxedSlots, []);
});

test('excluding every bottom relaxes gracefully instead of failing the deck', async () => {
  const bottoms = products.filter(({ macroCategory }) => macroCategory === 'bottom').map(({ id }) => id);
  const result = await recommendFashionDeck({
    ...base, request: { ...base.request, requiredIds: [], excludedIds: bottoms },
  });
  assert.equal(result.status, 'complete');
  assert.deepEqual(result.diagnostics.exclusions.relaxedSlots, ['bottom']);
});

test('an unbudgeted premium anchor completes with disclosed dampening, never a rejection', async () => {
  const premium = garment('derby-premium', 'black leather derby shoes', 'shoes', 'derby', { price: 2500000 });
  const extra = ['vi', 'vii', 'viii'].map((color) => garment(`derby-${color}`, `${color} leather derby shoes`, 'shoes', 'derby'));
  const result = await recommendFashionDeck({
    ...base,
    catalog: [...products, ...extra, premium],
    request: { sourceMode: 'catalog', style: 'classic', occasion: 'Work', weather: { temp: 28 },
      optionalLayer: true, preferences: {}, requiredIds: ['derby-premium'] },
  });
  assert.equal(result.status, 'complete');
  assert.ok(result.outfits.length > 0);
  for (const look of result.outfits) {
    assert.ok(look.items.some(({ id }) => id === 'derby-premium'));
    assert.ok(look.fashion.evidence.includes('unbudgeted_premium_selection_dampened'));
  }
});

test('price bands are per slot and currency, need evidence and cap the dampener', () => {
  const shoe = (id, price, currency = 'UZS') => ({ id, price, currency, macroCategory: 'shoes' });
  const catalog = [
    ...Array.from({ length: 9 }, (_, i) => shoe(`u${i}`, 100)),
    shoe('usp', 100000),
    ...Array.from({ length: 5 }, (_, i) => shoe(`e${i}`, 50 + i, 'EUR')),
    shoe('top1', 100),
  ];
  const profile = buildPriceProfile(catalog);
  assert.equal(profile['UZS|shoes'].count, 11);
  assert.equal(profile['UZS|shoes'].median, 100);
  assert.ok(!('EUR|shoes' in profile));
  assert.ok(!('UZS|top' in profile));
  const plain = [{ ...shoe('u0', 100) }];
  assert.deepEqual(pricePenaltyForLook(plain, profile), { penalty: 0, flagged: 0 });
  const hit = pricePenaltyForLook([{ ...shoe('usp', 100000) }], profile);
  assert.equal(hit.flagged, 1);
  assert.ok(hit.penalty > 0 && hit.penalty <= UNBUDGETED_PRICE_PENALTY_MAX);
  const mild = pricePenaltyForLook([{ ...shoe('m', 150) }], profile);
  assert.equal(mild.flagged, 0);
  assert.ok(mild.penalty > 0 && mild.penalty < hit.penalty);
  const capped = pricePenaltyForLook(
    [{ ...shoe('a', 100000) }, { ...shoe('b', 90000) }, { ...shoe('c', 80000) }], profile);
  assert.equal(capped.penalty, UNBUDGETED_PRICE_PENALTY_MAX);
  // Multiples beyond 2x continue differentiating instead of plateauing flat.
  const triple = pricePenaltyForLook([{ ...shoe('x3', 300) }], profile);
  const tenx = pricePenaltyForLook([{ ...shoe('x10', 1000) }], profile);
  assert.equal(triple.flagged, 1);
  assert.ok(tenx.penalty > triple.penalty && tenx.penalty <= UNBUDGETED_PRICE_PENALTY_MAX);
  assert.deepEqual(pricePenaltyForLook([{ ...shoe('usp', 100000) }], {}), { penalty: 0, flagged: 0 });
});

test('default catalog excludes only substantiated extreme relative price outliers, not luxury requests',()=>{
  const data=[400000,640000,849900,1000000,1200000,6500000,7400000,8500000,9100000,12000000,13000000,14000000]
    .map((price,i)=>garment(`p${i}`,'Wool tailored trousers','bottom','tailored-trouser',
      {price,currency:'UZS',brand:i===11?'Canali':'Other'}));
  const profile=buildPriceProfile(data);
  const basic=data[2],luxury=data[11];
  const context={sourceMode:'catalog',style:'old_money',occasion:'Casual',request:'Old Money Casual'};
  assert.equal(extremeUnrequestedCatalogPriceReason(basic,profile,context),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(luxury,profile,context),'extreme_unrequested_catalog_price_outlier');
  assert.equal(extremeUnrequestedCatalogPriceReason(luxury,profile,{...context,request:'Old Money luxury Canali'}),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(luxury,profile,{...context,preferences:{favoriteBrands:['CANALI']}}),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(luxury,profile,{...context,sourceMode:'wardrobe'}),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(luxury,profile,{...context,budget:{amount:15000000,currency:'UZS'}}),null);
  assert.equal(extremeUnrequestedCatalogPriceReason({...luxury,currency:'CAD'},profile,context),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(luxury,{'UZS|bottom':{accessible:800000,count:7}},context),null);
});

test('verified CBU FX compares a rare €595 jacket with affordable UZS layers',()=>{
  const usual=Array.from({length:24},(_,i)=>garment(`layer-${i}`,'Tailored linen jacket','outerwear','blazer',
    {price:900000+i*35000,currency:'UZS'}));
  const expensive=garment('aurelien-denim','Dark Blue Denim Leisure Blazer','outerwear','blazer',
    {price:595,currency:'EUR',brand:'Aurélien'});
  const rows=[...usual,expensive];
  const sameCurrency=buildPriceProfile(rows);
  assert.equal(extremeUnrequestedCatalogPriceReason(expensive,sameCurrency,
    {sourceMode:'catalog',request:'Old Money Casual'}),null,
    'no comparable EUR cohort exists, so never invent a benchmark');
  const cbu={UZS:1,EUR:15000,USD:12000,GBP:17500};
  const priced=buildPriceProfile(rows,cbu);
  const observed=observedPriceComparison(expensive,priced);
  assert.equal(observed.source,'verified_cbu_reference');
  assert.equal(observed.value,8925000);
  assert.ok(observed.band.count>=25);
  const context={sourceMode:'catalog',style:'old_money',occasion:'Casual',request:'Old Money Casual'};
  assert.equal(extremeUnrequestedCatalogPriceReason(expensive,priced,context),'extreme_unrequested_catalog_price_outlier');
  assert.ok(pricePenaltyForLook([expensive],priced).penalty>0.13);
  assert.ok(unbudgetedPriceSeedAdjustment(expensive,priced)<-0.22);
  assert.equal(extremeUnrequestedCatalogPriceReason(expensive,priced,{...context,request:'I want luxury clothes'}),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(expensive,priced,{...context,preferences:{favoriteBrands:['Aurélien']}}),null);
  const badRates=buildPriceProfile(rows,{UZS:2,EUR:15000,USD:12000,GBP:17500});
  assert.equal(extremeUnrequestedCatalogPriceReason(expensive,badRates,context),null,
    'no conversion without normalized, trusted FX shape');
});

test('verified cross-currency cohort catches €950 layer even when local EUR cohort is entirely luxury',()=>{
  const accessible=Array.from({length:24},(_,i)=>garment(`local-${i}`,
    'Unstructured Wool Blazer','outerwear','blazer',
    {price:900000+i*25000,currency:'UZS',brand:'Zara'}));
  const highEur=Array.from({length:24},(_,i)=>garment(`euro-${i}`,
    'Premium Wool Overshirt','outerwear','overshirt',
    {price:390+i*4,currency:'EUR',brand:'Luxury'}));
  const live=garment('aurelien-16011499471178','Navy Cashmere Blend Leisure Blazer',
    'outerwear','blazer',{price:950,currency:'EUR',brand:'Aurélien'});
  const rows=[...accessible,...highEur,live];
  const context={sourceMode:'catalog',style:'old_money',occasion:'Casual',request:'Old Money Casual'};
  const native=buildPriceProfile(rows);
  assert.ok(native['EUR|outerwear'].count>=24,'EUR cohort is well populated');
  assert.equal(extremeUnrequestedCatalogPriceReason(live,native,context),null,
    'the luxury-skewed native EUR pool did not detect this expensive layer');
  const verified=buildPriceProfile(rows,{UZS:1,EUR:15000,USD:12000,GBP:17500});
  const observed=observedPriceComparison(live,verified);
  assert.equal(observed.source,'verified_cbu_reference',
    'prefer trustworthy accessible UZS equivalents over biased EUR cohort');
  assert.equal(observed.value,14250000);
  assert.ok(observed.band.count>=49);
  assert.equal(extremeUnrequestedCatalogPriceReason(live,verified,context),
    'extreme_unrequested_catalog_price_outlier');
  assert.ok(unbudgetedPriceSeedAdjustment(live,verified)<-0.2);
  assert.equal(extremeUnrequestedCatalogPriceReason(live,verified,
    {...context,request:'Old Money luxury cashmere blazer'}),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(live,verified,
    {...context,preferences:{favoriteBrands:['Aurélien']}}),null);
  assert.equal(extremeUnrequestedCatalogPriceReason(live,verified,
    {...context,budget:{amount:2000,currency:'EUR'}}),null);
});

test('skewed luxury catalog uses observed accessible quartile to preserve affordable role choices',()=>{
  const rows=[];
  for(const [i,price] of [400000,640000,849900,1000000,1200000,6500000,7400000,8500000,9100000,12000000,13000000,14000000].entries())
    rows.push(garment(`bottom-${i}`,'Wool tailored trousers','bottom','tailored-trouser',{price,currency:'UZS'}));
  const profile=buildPriceProfile(rows);
  const band=profile['UZS|bottom'];
  assert.ok(band.accessible < band.median/2);
  const basic=rows[2],luxury=rows[9];
  assert.equal(unbudgetedPriceSeedAdjustment(basic,profile),0.065);
  assert.ok(unbudgetedPriceSeedAdjustment(luxury,profile)<-0.2);
  assert.ok(pricePenaltyForLook([luxury],profile).penalty > 0.1);
  assert.equal(unbudgetedPriceSeedAdjustment({...luxury,currency:'CAD'},profile),0,
    'never invent exchange rates for currencies without a price cohort');
});

test('unbudgeted styling strongly de-prioritizes a 9m UZS luxury knit without banning it', () => {
  const profile = {'UZS|top':{median:650000,count:30}};
  const ordinary = pricePenaltyForLook([{macroCategory:'top',price:800000,currency:'UZS'}],profile);
  const luxury = pricePenaltyForLook([{macroCategory:'top',price:8939235,currency:'UZS'}],profile);
  assert.ok(ordinary.penalty < 0.02);
  assert.ok(luxury.penalty > 0.16 && luxury.penalty <= UNBUDGETED_PRICE_PENALTY_MAX);
  assert.equal(luxury.flagged,1);
  assert.equal(explicitlyRequestsLuxury({style:'old_money',request:'work outfit'}),false);
  assert.equal(explicitlyRequestsLuxury({style:'old_money',request:'luxury designer workwear'}),true);
  assert.equal(explicitlyRequestsLuxury({style:'classic',request:'премиальный костюм'}),true);
});

test('price freshness dampener is bounded, shoppable-only and tier-scaled', () => {
  const offer = (priceFreshness, isShopItem = true) => ({
    id: 's', isShopItem, price: 100, currency: 'UZS', macroCategory: 'shoes', priceFreshness,
  });
  // Fresh and recent offers pay nothing; legacy items without the field pay nothing.
  assert.equal(priceFreshnessPenaltyForLook([offer('fresh')]), 0);
  assert.equal(priceFreshnessPenaltyForLook([offer('recent')]), 0);
  assert.equal(priceFreshnessPenaltyForLook([{ id: 'legacy', isShopItem: true }]), 0);
  // Stale and unknown offers pay a small, tier-scaled cost.
  const stale = priceFreshnessPenaltyForLook([offer('stale')]);
  const unknown = priceFreshnessPenaltyForLook([offer('unknown')]);
  assert.equal(stale, 0.0125);
  assert.equal(unknown, 0.007);
  assert.ok(stale > unknown);
  // Owned wardrobe pieces carry no merchant offer and pay nothing.
  assert.equal(priceFreshnessPenaltyForLook([offer('stale', false)]), 0);
  // Sum over a four-piece look is capped: beyond the near-tie margin, far
  // below the coherence weight, never enough to rescue a bad look.
  const fourStale = priceFreshnessPenaltyForLook(
    [offer('stale'), offer('stale'), offer('stale'), offer('stale')]);
  assert.equal(fourStale, PRICE_FRESHNESS_PENALTY_MAX);
  assert.equal(PRICE_FRESHNESS_PENALTY_MAX, 0.035);
  assert.ok(PRICE_FRESHNESS_PENALTY_MAX > 0.025, 'can reorder a near-tie');
  assert.ok(PRICE_FRESHNESS_PENALTY_MAX < 0.68 * 0.1, 'far below the coherence weight');
});

test('cached visual profiles attach only on exact SKU and source-hash match', () => {
  const row = {
    id: 'canali-jnt00137221',
    name: 'Navy blue lisle cotton jersey regular-fit crew neck',
    description: "Long-sleeved crew neck in lisle cotton jersey. The ribbed neckline and side slits define a simple, functional construction, while the quality of the yarn ensures a smooth, breathable feel. A style designed for the modern man's everyday outfits. Original listed price: 550 USD; converted with CBU reference rate dated 2026-10-28.",
    brand: 'Canali', category: 'tops', garment_type: 'upper_body',
    image_url: 'https://canalius.vtexassets.com/arquivos/ids/386110/T0804-MJ00002-300_a_.jpg.jpg?v=639275732505900000',
  };
  assert.equal(sourceHash(row), 'cf2824efe2e53bc2a9f7a50b43b90b44');
  assert.notEqual(sourceHash({ ...row, description: row.description + '!' }), 'cf2824efe2e53bc2a9f7a50b43b90b44');
  assert.notEqual(sourceHash({ ...row, image_url: row.image_url + '&x=1' }), 'cf2824efe2e53bc2a9f7a50b43b90b44');
});

test('the dev feasibility gate rejects unverified offers without throwing', () => {
  const ok = garment('shirt-white', 'white cotton shirt', 'top', 'shirt');
  // Listing evidence only: a pass never confirms live stock, size or delivery.
  assert.deepEqual(devLookFeasibility([ok]), { ok: true, evidence: 'listing-only', stock: 'not_checked' });
  assert.deepEqual(devLookFeasibility([{ ...ok, id: '  ' }]),
    { ok: false, reason: 'invalid_product_identity', evidence: 'listing-only', stock: 'not_checked' });
  assert.deepEqual(devLookFeasibility([{ ...ok, macroCategory: 'hat' }]),
    { ok: false, reason: 'unknown_slot', evidence: 'listing-only', stock: 'not_checked' });
  assert.deepEqual(devLookFeasibility([{ ...ok, imageUrl: 'http://plain/photo.jpg' }])
    , { ok: false, reason: 'unrenderable_photo', evidence: 'listing-only', stock: 'not_checked' });
  assert.deepEqual(devLookFeasibility([{ ...ok, shopUrl: 'not-a-url' }])
    , { ok: false, reason: 'missing_merchant_offer', evidence: 'listing-only', stock: 'not_checked' });
  assert.deepEqual(devLookFeasibility([{ ...ok, price: 0 }])
    , { ok: false, reason: 'unpriced_or_currency', evidence: 'listing-only', stock: 'not_checked' });
  assert.deepEqual(devLookFeasibility([{ ...ok, currency: 'usd' }])
    , { ok: false, reason: 'unpriced_or_currency', evidence: 'listing-only', stock: 'not_checked' });
  assert.deepEqual(devLookFeasibility(null), { ok: true, evidence: 'listing-only', stock: 'not_checked' });
});

test('single-currency looks earn the consistency preference, mixed looks do not', () => {
  const uzs = (id) => ({ id, currency: 'UZS' });
  assert.equal(singleCurrencyBonus([uzs('a'), uzs('b'), uzs('c')]), 0.02);
  assert.equal(singleCurrencyBonus([uzs('a'), { id: 'b', currency: 'USD' }]), 0);
  assert.equal(singleCurrencyBonus([]), 0);
  assert.equal(singleCurrencyBonus(null), 0);
});

// ---------------------------------------------------------------------------
// Elevated-register footwear tie-back: a bounded 0.015 score adjustment for
// trainer-only shoes at quiet styles on dressed occasions, only while the
// retrieval's admitted pool demonstrably contains a non-trainer option.
// Near-tie reorder only — never a reject, never casual/travel contexts.
// ---------------------------------------------------------------------------

test('elevated footwear register is an explicit quiet-style x dressed-occasion table', () => {
  const context = (style, occasion) => ({ style, occasion });
  assert.equal(elevatedFootwearRegisterContext(context('old_money', 'Gallery opening')), true);
  assert.equal(elevatedFootwearRegisterContext(context('classic', 'Conference')), true);
  assert.equal(elevatedFootwearRegisterContext(context('semi_classic', 'Dinner')), true);
  assert.equal(elevatedFootwearRegisterContext(context('old_money', 'Business meeting')), true);
  assert.equal(elevatedFootwearRegisterContext(context('classic', 'Work')), true);
  assert.equal(elevatedFootwearRegisterContext(context('old_money', 'Travel')), false);
  assert.equal(elevatedFootwearRegisterContext(context('old_money', 'Weekend')), false);
  assert.equal(elevatedFootwearRegisterContext(context('casual', 'Conference')), false);
  assert.equal(elevatedFootwearRegisterContext(context('minimalist', 'Dinner')), false);
  assert.equal(elevatedFootwearRegisterContext(context('streetwear', 'Business meeting')), false);
  assert.equal(elevatedFootwearRegisterContext(null), false);
  assert.equal(elevatedFootwearRegisterContext(context('old_money', null)), false);
});

test('trainer detection keeps the documented sleek low-top boundary', () => {
  const item = (name, subtype) => garment('shoe', name, 'shoes', subtype);
  assert.equal(trainerFootwearDescriptor({ slot: 'shoes', subtype: 'sneaker' }, item('Canvas Trainers', 'sneaker')), true);
  assert.equal(trainerFootwearDescriptor({ slot: 'shoes', subtype: 'sport-sneaker', athletic: true }, item('Running Sneakers', 'sport-sneaker')), true);
  // A generic "leather trainers" listing is still a trainer despite the
  // descriptor's minimal-sneaker aliasing.
  assert.equal(trainerFootwearDescriptor({ slot: 'shoes', subtype: 'minimal-sneaker' }, item('Casual Leather Trainers', 'minimal-sneaker')), true);
  // A deliberately minimal/clean/low-top silhouette keeps the quiet register.
  assert.equal(trainerFootwearDescriptor({ slot: 'shoes', subtype: 'minimal-sneaker' }, item('Clean White Low-Top Leather Sneakers', 'minimal-sneaker')), false);
  assert.equal(trainerFootwearDescriptor({ slot: 'shoes', subtype: 'loafer' }, item('Suede Loafers', 'loafer')), false);
  assert.equal(trainerFootwearDescriptor({ slot: 'shoes', subtype: 'derby' }, item('Leather Derby Shoes', 'derby')), false);
  assert.equal(trainerFootwearDescriptor({ slot: 'bottom', subtype: 'sneaker' }, item('Joggers', 'sneaker')), false);
});

test('footwear register penalty is bounded and skipped without feasible dress shoes', () => {
  const trainer = garment('trainer-generic', 'Casual Leather Trainers', 'shoes', 'minimal-sneaker');
  const sleek = garment('trainer-sleek', 'Clean White Low-Top Leather Sneakers', 'shoes', 'minimal-sneaker');
  const derby = garment('derby-brown', 'Brown Leather Derby Shoes', 'shoes', 'derby');
  const descriptorOf = (item) => ({ slot: item.macroCategory, subtype: item.subtype });
  const gallery = { style: 'old_money', occasion: 'Gallery opening' };
  // Trainer-only look at an elevated register with dress shoes feasible: the
  // bounded penalty fires (half the near-tie margin, never more).
  assert.equal(footwearRegisterPenaltyForLook([trainer], [descriptorOf(trainer)], gallery, true), FOOTWEAR_REGISTER_PENALTY);
  assert.ok(FOOTWEAR_REGISTER_PENALTY > 0 && FOOTWEAR_REGISTER_PENALTY < 0.025);
  // A sleek low-top is not treated as a trainer.
  assert.equal(footwearRegisterPenaltyForLook([sleek], [descriptorOf(sleek)], gallery, true), 0);
  assert.equal(footwearRegisterPenaltyForLook([derby], [descriptorOf(derby)], gallery, true), 0);
  // The only feasible shoes are trainers: nothing fires.
  assert.equal(footwearRegisterPenaltyForLook([trainer], [descriptorOf(trainer)], gallery, false), 0);
  // Casual styles and non-elevated occasions are outside the register.
  assert.equal(footwearRegisterPenaltyForLook([trainer], [descriptorOf(trainer)],
    { style: 'casual', occasion: 'Conference' }, true), 0);
  assert.equal(footwearRegisterPenaltyForLook([trainer], [descriptorOf(trainer)],
    { style: 'old_money', occasion: 'Travel' }, true), 0);
});

test('elevated-register deck keeps trainer looks eligible but visibly dampened and reordered', async () => {
  const catalog = [...products,
    garment('trainer-generic', 'Casual Leather Trainers', 'shoes', 'minimal-sneaker'),
    garment('trainer-canvas', 'Court Canvas Sneakers', 'shoes', 'sneaker')];
  // Semi-classic at a dressed occasion: trainers still pass the shared hard
  // gates (old_money/classic contexts reject sneaker subtypes outright), so
  // the register tie-back is the remaining near-tie correction.
  const request = { ...base.request, style: 'semi_classic', occasion: 'Conference',
    weather: { temp: 19 }, requiredIds: [], preferences: {}, budget: undefined };
  const result = await recommendFashionDeck({ ...base, catalog, request });
  assert.ok(result.outfits.length > 0);
  let trainerLooks = 0, dressLooks = 0;
  for (const look of result.outfits) {
    const shoes = look.items.filter(({ macroCategory }) => macroCategory === 'shoes');
    const allTrainer = shoes.length > 0 && shoes.every((shoe) =>
      trainerFootwearDescriptor({ slot: 'shoes', subtype: shoe.subtype }, shoe));
    assert.equal(look.fashion.evidence.includes('trainer_footwear_register_dampened'), allTrainer,
      'register evidence must match the actual footwear');
    if (allTrainer) trainerLooks += 1; else dressLooks += 1;
  }
  assert.ok(dressLooks >= 1, 'dress-shoe looks stay eligible and competitive');
  assert.ok(trainerLooks + dressLooks === result.outfits.length);
  // A trainer-only feasible pool (no dress shoes at all) pays nothing.
  const trainersOnly = [...products.filter(({ macroCategory }) => macroCategory !== 'shoes'),
    garment('trainer-generic', 'Casual Leather Trainers', 'shoes', 'minimal-sneaker'),
    garment('trainer-canvas', 'Court Canvas Sneakers', 'shoes', 'sneaker')];
  const sparse = await recommendFashionDeck({ ...base, catalog: trainersOnly, request });
  assert.ok(sparse.outfits.length > 0);
  for (const look of sparse.outfits) {
    assert.equal(look.fashion.evidence.includes('trainer_footwear_register_dampened'), false);
  }
});

test('the exclusion quality floor prefers a smaller honest deck over a much worse outfit', () => {
  const look = (id, score) => ({ id, fashion: { score } });
  const selected = [look('a', 0.85), look('b', 0.83), look('c', 0.50)];
  assert.deepEqual(applyExclusionQualityFloor(selected, 0.86, false), { kept: selected, limited: false });
  const floored = applyExclusionQualityFloor(selected, 0.86, true);
  assert.deepEqual(floored.kept.map(({ id }) => id), ['a', 'b']);
  assert.equal(floored.limited, true);
  const allWeak = applyExclusionQualityFloor([look('a', 0.5), look('b', 0.4)], 0.9, true);
  assert.deepEqual(allWeak.kept.map(({ id }) => id), ['a']);
  assert.equal(allWeak.limited, true);
});

test('shorts and athletic bottoms stay out of smart date nights but remain daytime options', async () => {
  const catalog = [...products,
    garment('short-denim', 'Blue denim shorts', 'bottom', 'shorts'),
    garment('short-athletic', 'Black training shorts', 'bottom', 'athletic-trouser')];
  const dateRequest = {
    sourceMode: 'catalog', style: 'semi_classic', occasion: 'Date night',
    weather: {}, optionalLayer: true, preferences: {}, requiredIds: [],
  };
  const date = await recommendFashionDeck({
    ...base, catalog, hardGate: async () => ({ ok: true }),
    priceToBudgetCurrency: (item, currency) => (item.currency === currency ? item.price : NaN),
    request: dateRequest,
  });
  assert.ok(date.outfits.length > 0);
  for (const look of date.outfits) {
    assert.ok(look.items.every(({ id }) => !id.startsWith('short-')));
  }
  const workRequest = { ...dateRequest, style: 'classic', occasion: 'Work' };
  const work = await recommendFashionDeck({
    ...base, catalog, hardGate: async () => ({ ok: true }),
    priceToBudgetCurrency: (item, currency) => (item.currency === currency ? item.price : NaN),
    request: workRequest,
  });
  assert.equal(work.status, 'complete');
});

test('optional briefs keep three-piece candidates in the shortlist beside layered looks', async () => {
  const brief = (id, layerPolicy, palette, silhouette) => ({
    id, name: id, roles: { top: ['shirt'], outerwear: ['blazer'], bottom: ['tailored-trouser'], shoes: ['derby'] },
    layerPolicy, palette, silhouette,
  });
  const retrieval = await shortlistRetrievalDeck({
    request: { sourceMode: 'catalog', style: 'classic', occasion: 'Work', weather: {},
      optionalLayer: true, preferences: {}, budget: { amount: 25000000, currency: 'UZS' } },
    catalog: products,
    hardGate: async () => ({ ok: true }),
    priceToBudgetCurrency: (item, currency) => (item.currency === currency ? item.price : NaN),
    creativeDirector: async () => [
      brief('opt-a', 'optional', ['white', 'navy'], 'clean'),
      brief('opt-b', 'optional', ['grey', 'black'], 'relaxed'),
      brief('opt-c', 'optional', ['beige', 'brown'], 'soft'),
      brief('req-a', 'required', ['white', 'grey'], 'tailored'),
      brief('req-b', 'required', ['navy', 'brown'], 'structured'),
      brief('req-c', 'required', ['black', 'charcoal'], 'sharp'),
    ],
    options: {},
  });
  const lens = new Set(retrieval.shortlist.map((c) => c.items.length));
  assert.ok(retrieval.shortlist.length > 0);
  assert.ok(lens.has(3), 'three-piece candidates must compete');
  assert.ok(lens.has(4), 'layered candidates must compete');
});

test('a confident visual rejection removes the lead even when the other candidate abstains', async () => {
  const baseline = await recommendFashionDeck(base);
  const result = await recommendFashionDeck({
    ...base, canJudgeOutfit: async () => true,
    visualCritic: async ([lead]) => [{
      candidateId: lead.id, visualCohesion: .4, referenceFidelity: .6, styleFit: .7,
      occasionFit: .7, formalityFit: .7, confidence: .9, reject: true,
      evidence: ['mock top and trouser contrast', 'mock shoe relationship', 'mock reference comparison'],
    }],
  });
  assert.equal(result.diagnostics.visualVerdict, 'ABSTAINED');
  assert.equal(result.outfits.length, 3);
  assert.ok(result.outfits.every(({ id, visualEvidence }) => id !== baseline.outfits[0].id && !visualEvidence));
});


test('New Clothing respects explicitly avoided brands without weakening structure and budget', async () => {
  const forbidden = garment('shirt-explicitly-avoided', 'white cotton shirt', 'top', 'shirt',
    {brand: 'Not My Brand'});
  const result = await recommendFashionDeck({
    ...base, catalog: [...products, forbidden],
    request: {
      ...base.request,
      preferences: {avoidColors: ['black'], avoidBrands: ['not my brand']},
    },
  });
  assert.equal(result.status, 'complete');
  for (const look of result.outfits) {
    assert.ok(look.items.every(i => i.brand !== 'Not My Brand'));
    assert.ok(look.items.some(i => i.id === 'shirt-white'));
    assert.ok(look.items.reduce((sum,i) => sum + i.price, 0) <= 750000);
  }
});

test('New Clothing emits product-grounded taste evidence for an explicit favorite', async () => {
  const catalog = products.map(i => i.id === 'shirt-white' ? {...i,brand:'Preferred House'} : i);
  const result = await recommendFashionDeck({
    ...base, catalog,
    request: {
      ...base.request,
      preferences: {
        favoriteColors: ['white'],
        favoriteBrands: ['PREFERRED HOUSE'],
        fitPreference: 'balanced',
        avoidColors: ['black'],
      },
    },
  });
  assert.equal(result.status, 'complete');
  for (const look of result.outfits) {
    assert.ok(look.items.some(i=>i.id==='shirt-white'));
    assert.ok(look.fashion.personalization.adjustment > 0);
    assert.equal(look.fashion.personalization.matchedItems >= 1, true);
    assert.ok(look.fashion.personalization.matches.some(m=>
      m.productId==='shirt-white' && m.type==='favorite_brand'));
    assert.ok(look.fashion.personalization.matches.every(m=>
      look.items.some(i=>i.id===m.productId)));
    assert.ok(look.fashion.personalization.adjustment<=.085);
  }
});

test('explicitly locked owned item overrides only its own brand exclusion', async () => {
  const owned = garment('shirt-white', 'white cotton shirt', 'top', 'shirt', {
    brand:'Avoided Label',isShopItem:false,isWardrobe:true,price:null,currency:null,
  });
  const catalog = [...products.filter(i=>i.id!=='shirt-white'),owned];
  const result = await recommendFashionDeck({
    ...base,catalog,
    request:{
      ...base.request,sourceMode:'mixed',requiredIds:['shirt-white'],
      preferences:{avoidBrands:['avoided label']},
      budget:undefined,
    },
  });
  assert.equal(result.status,'complete');
  for(const look of result.outfits){
    assert.ok(look.items.some(i=>i.id==='shirt-white'));
    assert.ok(look.items.every(i=>i.brand!=='Avoided Label'||i.id==='shirt-white'));
  }
});


test('short onboarding explores adjacent ideas without changing the requested dress code', async () => {
  assert.deepEqual(adjacentCreativeStyles('old_money','smart'),['semi_classic','minimalist']);
  assert.deepEqual(adjacentCreativeStyles('classic','formal'),[]);
  assert.deepEqual(adjacentCreativeStyles('casual','athletic'),[]);
  assert.deepEqual(adjacentCreativeStyles('unknown','smart'),[]);
  const result = await recommendFashionDeck({
    ...base,request:{
      ...base.request,style:'old_money',occasion:'Work',
      requiredIds:[],budget:{amount:1000000,currency:'UZS'},
      preferences:{}, // no large form, no guessed favorite colors/brands
    },
  });
  assert.ok(result.outfits.length > 0);
  assert.equal(result.diagnostics.neighborBriefs,2);
  assert.equal(result.diagnostics.directionVersion,'s6-three-directions-editorial-v5');
  assert.equal(result.outfits[0].direction.id,'signature');
  for(const outfit of result.outfits){
    assert.ok(['signature','refresh','discovery','alternative'].includes(outfit.direction.id));
    assert.ok(outfit.items.every(item=>item.id!=='snow-parka'&&item.id!=='training-shoe'));
    assert.ok(outfit.items.reduce((total,item)=>total+item.price,0)<=1000000);
    if(outfit.direction.id==='discovery'){
      assert.ok(outfit.direction.qualified);
      assert.ok(outfit.direction.evidence.structuralSlots.length>0 ||
        outfit.direction.evidence.paletteSlots.length>=3);
    }
  }
});

test('pinned anchor survives exploration and remains in every suggested direction', async()=>{
  const result=await recommendFashionDeck({
    ...base, request:{...base.request,preferences:{},requiredIds:['shirt-white']},
  });
  assert.ok(result.outfits.length>0);
  for(const look of result.outfits){
    assert.ok(look.items.some(x=>x.id==='shirt-white'));
    assert.ok(look.items.reduce((total,item)=>total+item.price,0)<=750000);
    assert.ok(look.direction);
  }
});


test('owner 2026-11-12: minimalist smart date excludes resort towelling tee and retro leather trainers', async () => {
  const smartDate = fashionStylingContext({style:'minimalist',occasion:'Date night',
    sourceMode:'catalog',weather:{},optionalLayer:true,preferences:{}});
  assert.equal(smartDate.dressCode,'smart');
  const casualDate = {...smartDate,dressCode:'casual'};
  const resortTee = garment('real-resort-tee',
    'Blue Turquoise Terry Towelling T-Shirt','top','t-shirt');
  const retroTrainer = garment('real-retro-shoe',
    'RETRO LEATHER TRAINERS','shoes','minimal-sneaker');
  const cleanSneaker = garment('quiet-low-top',
    'Clean White Low-Top Leather Sneakers','shoes','minimal-sneaker');
  assert.equal(rejectForUnsuitableDateNight(
    {slot:'bottom',subtype:'jeans',athletic:false},smartDate,
    garment('mislabelled-shorts','Blue denim shorts','bottom','jeans')),true);
  assert.equal(rejectForUnsuitableDateNight(
    {slot:'top',subtype:'t-shirt'},smartDate,resortTee),true);
  assert.equal(rejectForUnsuitableDateNight(
    {slot:'shoes',subtype:'minimal-sneaker',athletic:false},smartDate,retroTrainer),true);
  assert.equal(rejectForUnsuitableDateNight(
    {slot:'shoes',subtype:'minimal-sneaker',athletic:false},smartDate,cleanSneaker),false);
  assert.equal(rejectForUnsuitableDateNight(
    {slot:'top',subtype:'t-shirt'},casualDate,resortTee),false);
  assert.equal(rejectForUnsuitableDateNight(
    {slot:'shoes',subtype:'minimal-sneaker'},casualDate,retroTrainer),false);
  assert.equal(rejectUnpolishedDateNightLook([garment('tee','Plain White T-Shirt','top','t-shirt'),
    garment('chino','Grey Cotton Chinos','bottom','chino'),cleanSneaker],smartDate),true);
  assert.equal(rejectUnpolishedDateNightLook([garment('knit','Fine Merino Knit Sweater','top','fine-knit'),
    garment('chino','Grey Cotton Chinos','bottom','chino'),cleanSneaker],smartDate),false);
  assert.equal(rejectUnpolishedDateNightLook([garment('tee','Plain White T-Shirt','top','t-shirt'),
    garment('chino','Grey Cotton Chinos','bottom','chino'),cleanSneaker],casualDate),false);

  const catalog = [...products,resortTee,retroTrainer,cleanSneaker,
    garment('grey-knit','Fine Merino Knit Sweater Grey','top','fine-knit')];
  const result = await recommendFashionDeck({
    ...base,catalog,
    request:{sourceMode:'catalog',style:'minimalist',occasion:'Date night',
      weather:{},optionalLayer:true,preferences:{},requiredIds:[]},
  });
  assert.ok(result.outfits.length > 0);
  for(const look of result.outfits) {
    assert.ok(look.items.every(item=>!['real-resort-tee','real-retro-shoe'].includes(item.id)));
    assert.equal(rejectUnpolishedDateNightLook(look.items,smartDate),false);
  }
});


test('complete fashion decks expose a bounded whole-outfit assessment before Discovery selection', async()=>{
  const result = await recommendFashionDeck(base);
  assert.ok(result.outfits.length>=2);
  assert.equal(result.diagnostics.editorialQualityVersion,'s6-editorial-quality-v1');
  const lead=result.outfits[0];
  assert.ok(Number.isFinite(lead.fashion.editorial?.score));
  assert.ok(lead.fashion.editorial.score>=0 && lead.fashion.editorial.score<=1);
  for(const outfit of result.outfits) {
    const quality=outfit.fashion.editorial;
    assert.ok(quality&&Number.isFinite(quality.score));
    assert.ok(quality.adjustment>=-.08 && quality.adjustment<=.04);
    if(outfit.direction.id==='discovery'){
      assert.ok(quality.score>=.71);
      assert.ok(quality.score>=lead.fashion.editorial.score-.055);
    }
  }
  const rerun = await recommendFashionDeck(base);
  assert.deepEqual(rerun.outfits.map(x=>({id:x.id,quality:x.fashion.editorial})),
    result.outfits.map(x=>({id:x.id,quality:x.fashion.editorial})));
});

test('editorial v1 is isolated to New Clothing and does not rewrite mixed-source ranking', async()=>{
  const fromShop=await recommendFashionDeck(base);
  const mixed=await recommendFashionDeck({
    ...base, request:{...base.request,sourceMode:'mixed'},
  });
  assert.ok(fromShop.outfits.length>0&&mixed.outfits.length>0);
  assert.ok(fromShop.outfits.every(x=>Number.isFinite(x.fashion.editorial?.score)));
  assert.ok(mixed.outfits.every(x=>x.fashion.editorial.score===null&&x.fashion.editorial.adjustment===0));
});

test('Stylist 6 end-to-end returns three meaningfully named cards with short grounded reasoning',async()=>{
  const deck=await recommendFashionDeck(base);
  assert.equal(deck.diagnostics.deckCopyVersion,'s6-grounded-deck-copy-v5');
  assert.equal(deck.status,'complete');
  assert.equal(deck.outfits.length,3);
  assert.equal(new Set(deck.outfits.map(x=>x.concept.title.toLowerCase())).size,3);
  assert.ok(deck.outfits.every(x=>typeof x.description==='string'&&x.description.length>=35&&x.description.length<=300));
  assert.ok(deck.outfits.every(x=>!/(we saw your photo|your body type|perfect fit|guaranteed stock)/i.test(x.description)));
  assert.ok(deck.outfits[0].description.includes('Closest to your'));
  for(const card of deck.outfits.slice(1)){
    if(card.direction.id==='discovery') assert.ok(card.description.includes('new styling direction'));
    if(card.direction.id==='refresh') assert.ok(card.description.includes('different interpretation'));
    if(card.direction.id==='alternative') assert.ok(card.description.includes('not a separate discovery direction'));
  }
});

test('quiet smart styling declines explicit technical leisure outerwear, without a global jacket ban',()=>{
  const jacket = garment('tech','Navy Technical Leisure Jacket','outerwear','jacket');
  const ordinary = garment('blazer','Navy Technical Wool Blazer','outerwear','blazer');
  const desc = {slot:'outerwear',subtype:'jacket'};
  const quiet = {sourceMode:'catalog', style:'classic', dressCode:'smart',
    occasion:'Work',request:''};
  assert.equal(rejectQuietSmartLeisureLayer(desc,quiet,jacket),true);
  assert.equal(rejectQuietSmartLeisureLayer(desc,quiet,ordinary),false);
  assert.equal(rejectQuietSmartLeisureLayer(desc,{...quiet,style:'old_money',occasion:'Date night'},jacket),true);
  assert.equal(rejectQuietSmartLeisureLayer(desc,{...quiet,style:'old_money',occasion:'Casual',dressCode:'casual'},jacket),true,
    'the real old-money weekend preview must not sell a technical leisure blazer');
  const denimLeisure=garment('aurelien-16011498979658','Dark Blue Denim Leisure Blazer','outerwear','blazer');
  assert.equal(rejectQuietSmartLeisureLayer({slot:'outerwear',subtype:'blazer'},
    {...quiet,style:'old_money',occasion:'Casual',dressCode:'casual'},denimLeisure),true);
  assert.equal(rejectQuietSmartLeisureLayer({slot:'outerwear',subtype:'blazer'},
    {...quiet,style:'old_money',occasion:'Casual',dressCode:'casual',request:'Denim leisure blazer please'},denimLeisure),false);
  assert.equal(rejectQuietSmartLeisureLayer({slot:'outerwear',subtype:'blazer'},
    {...quiet,style:'casual',occasion:'Casual',dressCode:'casual'},denimLeisure),false);
  assert.equal(rejectQuietSmartLeisureLayer(desc,{...quiet,style:'old_money',occasion:'Casual',dressCode:'casual',request:'I want a technical leisure jacket'},jacket),false);
  assert.equal(rejectQuietSmartLeisureLayer(desc,{...quiet,style:'casual',occasion:'Travel'},jacket),false);
  assert.equal(rejectQuietSmartLeisureLayer(desc,{...quiet,sourceMode:'wardrobe'},jacket),false);
  assert.equal(rejectQuietSmartLeisureLayer(desc,{...quiet,request:'I want a technical leisure jacket'},jacket),false);
  assert.equal(rejectQuietSmartLeisureLayer({slot:'bottom'},quiet,jacket),false);
});

test('owner 2026-11-13: semi-classic smart date excludes clearly named reversible resort shell',()=>{
  const shell=garment('rust-resort','Rust Reversible Resort Jacket','outerwear','jacket');
  const tailored=garment('resort-blazer','Unstructured Resort Linen Blazer','outerwear','blazer');
  const reversibleTailored=garment('reversible-tailoring','Reversible Wool Tailored Blazer','outerwear','blazer');
  const descriptor={slot:'outerwear',subtype:'jacket'};
  const date={sourceMode:'catalog',style:'semi_classic',dressCode:'smart',
    occasion:'Romantic Date',request:''};
  assert.equal(rejectQuietSmartLeisureLayer(descriptor,date,shell),true);
  assert.equal(rejectQuietSmartLeisureLayer(descriptor,date,tailored),false);
  assert.equal(rejectQuietSmartLeisureLayer(descriptor,date,reversibleTailored),false);
  assert.equal(rejectQuietSmartLeisureLayer(descriptor,{...date,style:'casual'},shell),false);
  assert.equal(rejectQuietSmartLeisureLayer(descriptor,{...date,dressCode:'casual'},shell),false);
  assert.equal(rejectQuietSmartLeisureLayer(descriptor,{...date,sourceMode:'wardrobe'},shell),false);
  assert.equal(rejectQuietSmartLeisureLayer(descriptor,{...date,request:'I want a reversible resort jacket'},shell),false);
});

test('classic work deck avoids explicit technical leisure shells, but still returns valid looks',async()=>{
  const tech = garment('tech','Navy Technical Leisure Jacket','outerwear','jacket');
  const catalog=[...products,tech];
  const request={...base.request,weather:{temp:15},budget:{amount:1250000,currency:'UZS'},optionalLayer:false};
  const deck=await recommendFashionDeck({...base,request,catalog});
  assert.ok(deck.outfits.length>0);
  assert.ok(deck.outfits.every(look=>!look.items.some(item=>item.id===tech.id)));
});

test('quiet-style smart requests reject known clunky soles and unsolicited denim only where appropriate',()=>{
  const date={sourceMode:'catalog',style:'old_money',dressCode:'smart',occasion:'Date night',request:''};
  const work={...date,style:'semi_classic',occasion:'Work'};
  const jean={slot:'bottom',subtype:'jeans',casualSole:false};
  const loafer={slot:'shoes',subtype:'loafer',casualSole:true,soleProfile:'comfort'};
  const derby={slot:'shoes',subtype:'derby',casualSole:false,soleProfile:'dress'};
  assert.equal(rejectPolishedContextMismatch(jean,date,{}),true);
  assert.equal(rejectPolishedContextMismatch(jean,{...date,request:'Wear dark jeans'},{}),false);
  assert.equal(rejectPolishedContextMismatch(jean,{...date,style:'casual'},{}),false);
  assert.equal(rejectPolishedContextMismatch(loafer,date,{}),true);
  assert.equal(rejectPolishedContextMismatch(loafer,work,{}),true);
  assert.equal(rejectPolishedContextMismatch(derby,date,{}),false);
  assert.equal(rejectPolishedContextMismatch(loafer,{...date,dressCode:'casual'},{}),false);
  assert.equal(rejectPolishedContextMismatch(loafer,{...work,sourceMode:'wardrobe'},{}),false);
  assert.equal(rejectPolishedContextMismatch(loafer,{...work,request:'chunky loafers please'},{}),false);
});

test('Old Money smart date does not recommend known casual-soled shoes or unrequested jeans', async()=>{
  const catalog=[
    ...products,
    garment('jeans-green','Dark green straight denim jeans','bottom','jeans'),
    garment('geox-u66mac0009bc9999','Flextride Plus Leather Loafers','shoes','loafer'),
  ];
  const result=await recommendFashionDeck({
    ...base,catalog,
    request:{...base.request,style:'old_money',occasion:'Date night',brief:'Date night',
      requiredIds:[],preferences:{},budget:undefined},
  });
  assert.ok(result.outfits.length>=1);
  assert.ok(result.outfits.every(look => look.items.every(
    item => !['jeans-green','geox-u66mac0009bc9999'].includes(item.id))));
});

// ---------------------------------------------------------------------------
// Gate D: explicit feedback taste (s6-feedback-taste-v2). The adjustment is
// capped, decayed and applied after every hard gate; without it the deck is
// byte-identical legacy ranking.
// ---------------------------------------------------------------------------

test('feedback adjustment surfaces in scoring diagnostics only when explicit rows exist', async () => {
  const now = Date.now();
  const ratedAt = new Date(now - 86_400_000).toISOString();
  const rows = [
    { rating: 1, item_ids: ['shirt-navy', 'trouser-grey', 'derby-navy'], concept_id: 'precise-office', direction: 'signature', created_at: ratedAt },
    { rating: 1, item_ids: ['shirt-navy', 'trouser-grey', 'derby-navy'], concept_id: 'precise-office', direction: 'signature', created_at: ratedAt },
    { rating: -1, item_ids: ['shirt-white'], concept_id: 'precise-office', direction: 'signature', created_at: ratedAt },
    { rating: -1, item_ids: ['shirt-white'], concept_id: 'precise-office', direction: 'signature', created_at: ratedAt },
  ];
  const request = { ...base.request, requiredIds: [] };
  const run = (rows) => recommendFashionDeck({ ...base, request, ...(rows ? { feedbackTaste: feedbackTasteModel(rows, now) } : {}) });
  const baseline = await run(null);
  const liked = await run(rows);
  assert.equal(baseline.diagnostics.feedbackTasteActive, false);
  assert.equal(baseline.diagnostics.feedbackTasteVersion, 's6-feedback-taste-v2');
  for (const look of baseline.outfits) {
    assert.equal(look.fashion.personalization.feedback, undefined);
  }
  assert.equal(liked.diagnostics.feedbackTasteActive, true);
  const diagnostics = liked.outfits.map((look) => look.fashion.personalization.feedback).filter(Boolean);
  assert.ok(diagnostics.length >= 1, 'the adjustment must be visible per look');
  for (const entry of diagnostics) {
    assert.equal(entry.version, 's6-feedback-taste-v2');
    assert.ok(Math.abs(entry.adjustment) <= 0.06);
    assert.ok(entry.matches.every((match) => match.type === 'feedback_item'));
  }
  // Signature selection follows the liked lead without breaking any deck
  // invariant: complete deck, budgeted, same-currency, feasible garments.
  assert.equal(liked.status, 'complete');
  const signature = liked.outfits[0].items;
  assert.ok(signature.some(({ id }) => id === 'shirt-navy'), 'the liked shirt leads');
  assert.ok(signature.every(({ id }) => id !== 'shirt-white'), 'the twice-disliked shirt is avoided');
  assert.ok(signature.reduce((sum, { price }) => sum + price, 0) <= 750000);
});

test('opposite feedback flips deck ordering over the identical catalog', async () => {
  const now = Date.now();
  const ratedAt = new Date(now - 86_400_000).toISOString();
  const row = (rating, ids) => ({ rating, item_ids: ids, concept_id: 'precise-office', direction: 'signature', created_at: ratedAt });
  const liked = [row(1, ['shirt-white', 'trouser-grey']), row(1, ['shirt-white', 'trouser-grey'])];
  const disliked = [row(-1, ['shirt-white', 'trouser-grey']), row(-1, ['shirt-white', 'trouser-grey'])];
  const request = { ...base.request, requiredIds: [] };
  const run = (rows) => recommendFashionDeck({ ...base, request, feedbackTaste: feedbackTasteModel(rows, now) });
  const a = await run(liked);
  const b = await run(disliked);
  const serial = (result) => result.outfits.map((look) => look.items.map(({ id }) => id).join('+')).join('|');
  assert.notEqual(serial(a), serial(b), 'reversed taste must reorder the deck');
});

test('feedback is adjustment-only: a locked anchor survives a doubled dislike', async () => {
  const now = Date.now();
  const ratedAt = new Date(now - 86_400_000).toISOString();
  const rows = [
    { rating: -1, item_ids: ['shirt-white'], created_at: ratedAt },
    { rating: -1, item_ids: ['shirt-white'], created_at: ratedAt },
  ];
  const result = await recommendFashionDeck({
    ...base, feedbackTaste: feedbackTasteModel(rows, now),
  });
  assert.equal(result.status, 'complete');
  for (const look of result.outfits) {
    assert.ok(look.items.some(({ id }) => id === 'shirt-white'), 'locked anchor dropped');
  }
  // The dislike is still honestly visible in the anchor look's diagnostics.
  const anchorFeedback = result.outfits[0].fashion.personalization.feedback;
  assert.ok(anchorFeedback && anchorFeedback.adjustment < 0);
});

test('inert or malformed feedback models never perturb ranking', async () => {
  const baseline = await recommendFashionDeck(base);
  for (const feedbackTaste of [null, undefined, {}, { active: false }, feedbackTasteModel([], Date.now())]) {
    const result = await recommendFashionDeck({ ...base, feedbackTaste });
    assert.deepEqual(result.outfits, baseline.outfits);
  }
});

test('elevated register covers date nights and dampens unrequested henleys/tank tops cleanly', () => {
  assert.equal(elevatedFootwearRegisterContext({ style: 'old_money', occasion: 'Date night' }), true);
  assert.equal(elevatedFootwearRegisterContext({ style: 'smart_casual', occasion: 'Date night' }), true);
  assert.equal(elevatedFootwearRegisterContext({ style: 'classic', occasion: 'Wedding' }), true);
  const henley = garment('h1', 'Ribbed Long Sleeved Henley Shirt', 'top', 'shirt');
  const tank = garment('t1', 'Ribbed High Neck Tank Top', 'top', 'top');
  const poplin = garment('s1', 'Slim Fit Cotton Dress Shirt', 'top', 'shirt');
  const biz = { sourceMode: 'catalog', style: 'classic', occasion: 'Business meeting', request: '' };
  assert.equal(elevatedBasePolishPenaltyForLook([henley], [], biz), ELEVATED_BASE_POLISH_PENALTY);
  assert.equal(elevatedBasePolishPenaltyForLook([poplin], [], biz), 0);
  assert.equal(elevatedBasePolishPenaltyForLook([tank], [], { sourceMode: 'catalog', style: 'smart_casual', occasion: 'Date night', request: '' }), ELEVATED_BASE_POLISH_PENALTY);
  assert.equal(elevatedBasePolishPenaltyForLook([tank], [], { sourceMode: 'catalog', style: 'smart_casual', occasion: 'Date night', request: 'layered tank top' }), 0);
  assert.equal(elevatedBasePolishPenaltyForLook([henley], [], { sourceMode: 'wardrobe', style: 'classic', occasion: 'Business meeting', request: '' }), 0);
});

test('quiet-office finish is a bounded rank signal, not a gate or a wardrobe override', async()=>{
  const unanchored = await recommendFashionDeck({
    ...base, request:{...base.request,requiredIds:[],weather:{temp:18},
      budget:{amount:1200000,currency:'UZS'},preferences:{}},
  });
  assert.ok(unanchored.outfits.length>0);
  assert.equal(unanchored.diagnostics.fashionFinishVersion,'s6-quiet-office-finish-v1');
  for(const look of unanchored.outfits){
    const finish=look.fashion.finish;
    assert.equal(finish.active,true);
    assert.ok(finish.adjustment>=-.045&&finish.adjustment<=.038);
    assert.ok(finish.evidence.every(x=>typeof x==='string'));
  }
  const locked=await recommendFashionDeck(base);
  assert.ok(locked.outfits.length>0);
  assert.ok(locked.outfits.every(look=>look.fashion.finish.active===false &&
    look.fashion.finish.adjustment===0));
});


test('hosted visual challengers include different known outerwear shapes when rescue capacity ties',()=>{
  const alternative=(id,score)=>({id,items:[],fashion:{score}});
  const same=alternative('blazer-duplicate',.93);
  const different=alternative('real-overcoat-direction',.90);
  assert.deepEqual(rankVisualChallengerPool([
    {look:same,rescueGain:0,capacityGain:0,outerwearGain:0,unseenTop:1,difference:.5},
    {look:different,rescueGain:0,capacityGain:0,outerwearGain:1,unseenTop:0,difference:.4},
  ]).map(x=>x.id),['real-overcoat-direction','blazer-duplicate']);
});


test('independently verified product photos prioritize an explicitly permitted personal palette', () => {
  const colored=(id,color,slot)=>{
    const row=garment(id,'Color unspecified '+slot,slot,slot==='outerwear'?'blazer':slot==='bottom'?'tailored-trouser':slot==='shoes'?'derby':'shirt');
    const hash='f'.repeat(32);
    return {...row,visualSourceHash:hash,visualFashion:{version:1,sourceHash:hash,
      imageUrl:row.imageUrl,imageSha256:'a'.repeat(64),model:'siglip2',revision:'color-r1',
      attributes:{color:{value:color,confidence:0.93,margin:0.63,evidence:'image-model'}}}};
  };
  const allPermitted={items:[colored('p1','cream','top'),colored('p2','brown','outerwear'),
    colored('p3','beige','bottom'),colored('p4','black','shoes')]};
  const preference={favoriteColors:['cream','beige','brown'],avoidColors:['navy','grey']};
  const safe=photographicPaletteEvidence(allPermitted,preference);
  assert.equal(safe.verified,4);
  assert.equal(safe.preferred,3);
  assert.equal(safe.blocked,0);
  assert.ok(safe.score>1);
  const unknown={items:[...allPermitted.items.slice(0,2),
    garment('unknown-pants','Unknown tailored pants','bottom','tailored-trouser'),
    garment('unknown-shoes','Leather footwear','shoes','derby')]};
  const sparse=photographicPaletteEvidence(unknown,preference);
  assert.equal(sparse.verified,2);
  assert.ok(sparse.score<safe.score,'unknown photo colors must not outrank actual permitted photo evidence');
  const violating={items:[...allPermitted.items.slice(0,2),colored('navy','navy','bottom'),
    allPermitted.items[3]]};
  const banned=photographicPaletteEvidence(violating,preference);
  assert.equal(banned.blocked,1);
  assert.equal(banned.score,-1,'known excluded photographic color is not an alternative');
  const anchored=photographicPaletteEvidence(violating,preference,['navy']);
  assert.equal(anchored.blocked,0,'a specifically pinned garment is a direct user instruction');
  const noPreference=photographicPaletteEvidence(allPermitted,{});
  assert.ok(noPreference.score>=1,'no policy is invented when the user did not specify exclusions');
});


test('visual rescue inventory counts only independently styled triples with different actual SKUs',()=>{
  const make=(id,layer)=>({id,items:[
    garment(id+'-top','Refined upper garment '+id,'top',
      ({one:'shirt',two:'fine-knit',three:'polo',four:'dress-shirt'})[id]),
    garment(layer,'Wool Cardigan '+layer,'outerwear','cardigan'),
    garment(id+'-pants','Refined trousers '+id,'bottom',
      ({one:'tailored-trouser',two:'chino',three:'trouser',four:'jeans'})[id]),
    garment(id+'-shoes','Leather Derby '+id,'shoes','derby'),
  ]});
  const looks=[make('one','shared-cardigan'),make('two','shared-cardigan'),
    make('three','third-cardigan')];
  assert.equal(visualProductUniqueTripleCount(looks),0,
    'three NVIDIA-reviewed outfit architectures are not a unique deck if two reuse a SKU');
  assert.equal(visualProductUniqueTripleCount([...looks,make('four','fourth-cardigan')]),2);
  assert.ok(visualRescueTripleCount(looks)>0,'architecture difference alone is weaker evidence');
  assert.equal(visualProductUniqueTripleCount(looks,['shared-cardigan']),1,
    'the exact owner-requested piece may repeat without pretending two new merchant items are different');
  const candidates=[{look:{id:'unique',fashion:{score:.88}},uniqueTripleGain:2,
    rescueGain:1,capacityGain:0,difference:.6},
    {look:{id:'reused',fashion:{score:.93}},uniqueTripleGain:0,
    rescueGain:1,capacityGain:0,difference:.6}];
  assert.deepEqual(rankVisualChallengerPool(candidates).map(c=>c.id),['unique','reused']);
});


test('polished +13C dinner needs four intentional garments, while warm, casual and explicit no-jacket requests stay personal', async()=>{
  const baseDate={sourceMode:'catalog',style:'semi_classic',occasion:'Date night',
    brief:'Refined semi-classic outfit for a nice dinner date with polished footwear',
    weather:{temp:13},optionalLayer:true,preferences:{avoidColors:['navy','grey']}};
  const context=fashionStylingContext(baseDate);
  assert.equal(polishedEveningLayerRequired(context),true);
  assert.equal(polishedEveningLayerRequired(fashionStylingContext({...baseDate,weather:{temp:25}})),false);
  assert.equal(polishedEveningLayerRequired(fashionStylingContext({...baseDate,occasion:'Weekend'})),false);
  assert.equal(polishedEveningLayerRequired(fashionStylingContext({...baseDate,brief:'Relaxed casual walk and a date'})),false);
  assert.equal(polishedEveningLayerRequired(fashionStylingContext({...baseDate,brief:'Polished dinner, without jacket'})),false);
  assert.equal(polishedEveningLayerRequired(fashionStylingContext({...baseDate,sourceMode:'wardrobe'})),false);
  const r=await recommendFashionDeck({...base,request:{...baseDate,preferences:{}}});
  assert.ok(r.outfits.length>0,'source-backed catalog should furnish a date outfit in the known fixture');
  assert.ok(r.outfits.every(o=>o.items.some(item=>item.macroCategory==='outerwear') && o.items.length===4),
    'no bare short-sleeve polo and dress trousers at +13°C in a refined dinner deck');
});


test('strict personal colors preferentially spend paid visual calls on photographically verified safe alternatives',async()=>{
  const hash='d'.repeat(32);
  const withPhotoColor=item=>{
    const seen=/(?:white|navy|cream|grey|beige|brown|black|charcoal|tan|burgundy)/i.exec(item.id)?.[0]?.toLowerCase()||'brown';
    return {...item,visualSourceHash:hash,visualFashion:{version:1,sourceHash:hash,
      imageUrl:item.imageUrl,imageSha256:createHash('sha256').update(item.id).digest('hex'),
      model:'siglip2',revision:'qa-safe-1',
      attributes:{color:{value:seen==='charcoal'?'grey':seen,confidence:.94,margin:.53,evidence:'image-model'}}}};
  };
  const catalog=[...products.map(withPhotoColor),
    garment('camel-cardigan','Fine Wool Camel Cardigan','outerwear','cardigan'),
    garment('beige-chino','Beige cotton chinos','bottom','chino'),
    garment('cream-polo','Cream fine-knit polo','top','polo')].map(withPhotoColor);
  const preferences={avoidColors:['navy'],favoriteColors:['cream','beige','brown']};
  const request={...base.request,preferences};
  let sent=[];
  const result=await recommendFashionDeck({catalog,request,referenceBriefs:refs,
    hardGate:async()=>({ok:true}),priceToBudgetCurrency:i=>i.price,
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      sent=batch;
      return batch.map(look=>admittedVisualVerdict(look,{
        slotColors:Object.fromEntries(look.items.map(i=>[i.macroCategory,'brown'])),
        referenceless:true,styleFit:.87,occasionFit:.91,formalityFit:.88,
      }));
    },
  });
  assert.ok(sent.length>=4,'creative fashion shortlist must provide photo-safe alternatives for NVIDIA');
  assert.ok(sent.every(look=>!photographicPaletteEvidence(look,preferences,request.requiredIds).blocked),
    'a known banned photographic hue must not consume one of eight 120B calls');
  assert.ok(sent.filter(look=>{const p=photographicPaletteEvidence(look,preferences,request.requiredIds);return p.verified>=Math.min(3,p.total)}).length>=3,
    'the model should see multiple actual-photo grounded alternatives, not only uncertain-color text metadata');
  assert.ok(sent.length<=8);
});


test('AI Fashion Director chooses real shortlisted whole looks before independent photo critique', async()=>{
  let called=0,reviewed=[];
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:1200000,currency:'UZS'},requiredIds:[]};
  const deck=await recommendFashionDeck({
    ...base,request,referenceBriefs:[],visualDeckReview:true,
    canJudgeOutfit:async()=>true,
    selectDirectorFinalists:async({options,context})=>{
      called++;
      assert.ok(options.length>=6,'real complete candidates must exist for the model');
      assert.equal(context.style,'classic');
      assert.ok(options.every(x=>!Object.hasOwn(x,'look')&&!Object.hasOwn(x,'id')),
        'neither raw SKUs nor original look objects reach the hosted selector');
      return {status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1};
    },
    visualCritic:async batch=>{
      reviewed=batch;return batch.map(candidate=>admittedVisualVerdict(candidate));
    },
  });
  assert.equal(called,1);
  assert.equal(deck.diagnostics.modelFashionSelection.status,'selected');
  assert.equal(deck.diagnostics.modelFashionSelection.chosen,6);
  assert.ok(reviewed.length>=6&&reviewed.length<=8);
  assert.ok(deck.outfits.every(look=>reviewed.some(x=>x.id===look.id)));
  assert.ok(deck.outfits.every(look=>Array.isArray(look.visualEvidence)),
    'only independently photo-approved model choices are displayed');
});
test('AI Fashion Director provider timeout restores legacy editorial admission',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:1200000,currency:'UZS'},requiredIds:[]};
  const deck=await recommendFashionDeck({
    ...base,request,referenceBriefs:[],visualDeckReview:true,
    canJudgeOutfit:async()=>true,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[],providerCalls:1}),
    visualCritic:async batch=>batch.map(candidate=>admittedVisualVerdict(candidate)),
  });
  assert.equal(deck.diagnostics.modelFashionSelection.status,'timeout');
  assert.equal(deck.diagnostics.modelFashionSelection.chosen,0);
  assert.ok(deck.outfits.every(look=>Array.isArray(look.visualEvidence)),
    'an AI outage is not an unreviewed-fashion approval');
});


test('AI-led catalog defers stylistic product vetoes but preserves user hard exclusions',()=>{
  const {item,context}={item:garment('cotton-tee','Plain Cotton T-shirt','top','t-shirt'),
    context:{sourceMode:'catalog',style:'classic',occasion:'work',dressCode:'smart',preferences:{}}};
  // Import the domain gate via a direct dynamic module to prove its real
  // default contract is unchanged for production S5 and legacy S6.
  return import('../../src/domain/garmentContext.ts').then(({garmentContextReason})=>{
    assert.equal(garmentContextReason(item,context),'work_requires_smart_base');
    assert.equal(garmentContextReason(item,context,{deferStylistic:true}),null);
    assert.equal(garmentContextReason(item,{...context,preferences:{avoidColors:['red']}},
      {deferStylistic:true}),null);
    const red=garment('red','Red Cotton T-shirt','top','t-shirt');
    assert.equal(garmentContextReason(red,{...context,preferences:{avoidColors:['red']}},
      {deferStylistic:true}),'excluded_color');
  });
});


test('model-led taste deferral never leaks banned product into legacy timeout recovery',async()=>{
  const improbable=garment('terry-resort-top',
    'Yellow Terry Towelling Resort Shirt','top','shirt');
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:1200000,currency:'UZS'},requiredIds:[]};
  let called=0;
  const result=await recommendFashionDeck({
    ...base,catalog:[...products,improbable],request,referenceBriefs:[],
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    selectDirectorFinalists:async()=>{
      called++;return {status:'timeout',tokens:[],providerCalls:1};
    },
    visualCritic:async batch=>batch.map(c=>admittedVisualVerdict(c)),
  });
  assert.equal(called,1);
  assert.equal(result.diagnostics.modelFashionSelection.status,'timeout');
  assert.ok(result.outfits.every(look=>
    look.items.every(item=>item.id!==improbable.id)),
    'timeout must restore full old product-level stylistic admission, not only the late cross-slot veto');
});

test('AI photo review portfolio rescues three truly disjoint, independent outfits before paid vision',()=>{
  const mk=(id,top,bottom,shoes,layer)=>({
    id,briefId:layer?'layer':'base',fashion:{score:0.89},
    items:[
      garment(id+'-top',top+' shirt','top',top),
      ...(layer?[garment(id+'-layer',layer+' coat','outerwear',layer)]:[]),
      garment(id+'-bottom',bottom+' trousers','bottom',bottom),
      garment(id+'-shoes',shoes+' shoes','shoes',shoes),
    ],
  });
  const clones=Array.from({length:6},(_,i)=>({
    ...mk('clone-'+i,'shirt','trouser','loafer',null),
    items:[garment('COMMON-TOP','White Shirt','top','shirt'),
      garment('COMMON-BOTTOM','Grey Trousers','bottom','trouser'),
      garment('shoe-'+i,'Loafer '+i,'shoes','loafer')],
    fashion:{score:0.95},
  }));
  const knit=mk('knit','fine-knit','chino','chelsea','cardigan');
  const suit=mk('suit','dress-shirt','tailored-trouser','oxford','blazer');
  const relaxed=mk('relaxed','polo','jeans','minimal-sneaker',null);
  const options=[...clones,knit,suit,relaxed];
  assert.equal(visualProductUniqueTripleCount(clones),0);
  const trio=chooseIndependentPhotoReviewTrio(options,clones);
  assert.equal(trio.length,3);
  assert.equal(visualProductUniqueTripleCount(trio),1);
  assert.ok(trio.some(x=>x.id==='knit'));
  assert.ok(trio.some(x=>x.id==='suit'));
  assert.ok(trio.filter(x=>!x.id.startsWith('clone-')).length>=2,
    'the slate must include two structural directions rather than repeated base items');
  assert.ok(trio.every(look=>options.some(x=>x.id===look.id)));
});

test('photo critic gets a portfolio of independent SKU-unique rescue looks, not repeated model favorites',()=>{
  const mk=(i,top,bottom,shoe,layer)=>({
    id:'portfolio-'+i,briefId:'portfolio-brief-'+i,
    fashion:{score:0.94-i*0.006},
    items:[
      garment('portfolio-'+i+'-top',top+' shirt','top',top),
      ...(layer?[garment('portfolio-'+i+'-coat',layer+' layer','outerwear',layer)]:[]),
      garment('portfolio-'+i+'-bottom',bottom+' trouser','bottom',bottom),
      garment('portfolio-'+i+'-shoes',shoe+' shoes','shoes',shoe),
    ],
  });
  const goods=[
    mk(0,'dress-shirt','tailored-trouser','oxford','blazer'),
    mk(1,'fine-knit','chino','loafer','cardigan'),
    mk(2,'polo','jeans','chelsea','coat'),
    mk(3,'shirt','trouser','derby','overshirt'),
    mk(4,'dress-shirt','chino','loafer','coat'),
    mk(5,'fine-knit','trouser','chelsea','blazer'),
    mk(6,'shirt','tailored-trouser','derby','cardigan'),
    mk(7,'polo','jeans','oxford','overshirt'),
  ];
  const nominated=goods.slice(0,6);
  const slate=assembleIndependentVisualPortfolio(goods,nominated,[],undefined,8);
  assert.equal(slate.length,8,'all eight paid slots can reach independent photos');
  assert.ok(visualProductUniqueTripleCount(slate)>0);
  assert.ok(visualPortfolioSingleVetoResilience(slate)>0,
    'any ONE rejected NVIDIA candidate must still leave a real independently purchasable triple');
  for(let i=0;i<slate.length;i++)for(let j=i+1;j<slate.length;j++){
    assert.ok(slate[i].items.every(a=>slate[j].items.every(b=>a.id!==b.id)),
      'no single SKU should be used in multiple paid-review slots when inventory suffices');
  }
});

test('catalog-only public fashion title context never leaks from owned wardrobe preview',()=>{
  const testLook={id:'abc',briefId:'house',fashion:{score:0.91},
    items:[
      garment('private-top','PUBLIC Resort Terry Shirt','top','shirt'),
      garment('private-bottom','Stone Tailored Trousers','bottom','trouser'),
      garment('private-shoes','Brown Leather Loafers','shoes','loafer'),
    ]};
  const privateLook=directorSlatePreview([testLook]);
  assert.equal(privateLook[0].items[0].merchantLabel,undefined,
    'default and wardrobe preview must never transmit user-owned names');
  const catalogLook=directorSlatePreview([testLook],[],
    {includePublicCatalogNames:true});
  assert.ok(catalogLook[0].items[0].merchantLabel.includes('Resort Terry'),
    'public catalog titles should tell the AI the garment purpose');
  assert.equal(catalogLook[0].qualityHint,0.91);
});


test('visual portfolio resilience is grounded in product-unique triples, not fabricated approvals',()=>{
  assert.equal(visualPortfolioSingleVetoResilience([],[]),0);
  assert.equal(visualPortfolioSingleVetoResilience([{id:'x'}],[]),0);
  const make=(n,slot)=>garment('r-'+slot+'-'+n,slot+' '+n,slot,slot);
  const three=[0,1,2].map(n=>({
    id:'slot-'+n,items:[
      make(n,'top'),make(n,'bottom'),make(n,'shoes')],
    fashion:{score:0.91},
  }));
  assert.equal(visualPortfolioSingleVetoResilience(three),0,
    'a three-card slate has no backup even when all photos pass');
  const broken=[...three,{...three[0],id:'duplicate',items:three[0].items}];
  assert.equal(visualPortfolioSingleVetoResilience(broken),0,
    'a repeat of one source product is not a genuine independent backup');
});


test('formal photo portfolio inspects eight independent genuine suit sets even with same four role subtypes',()=>{
  const mk=(i)=>({
    id:'tailoring-'+i,briefId:'formal-brief',fashion:{score:.93-i*.004},
    items:[
      garment('tailoring-shirt-'+i,'White Oxford Shirt '+i,'top','dress-shirt'),
      garment('tailoring-jacket-'+i,['navy','grey','brown','black'][i%4]+' Wool Suit Blazer','outerwear','blazer',{
        color:['navy','grey','brown','black'][i%4],
      }),
      garment('tailoring-bottom-'+i,['navy','grey','brown','black'][i%4]+' Tailored Trousers','bottom','tailored-trouser',{
        color:['navy','grey','brown','black'][i%4],
      }),
      garment('tailoring-shoes-'+i,'Leather Oxford Shoes '+i,'shoes','oxford'),
    ],
  });
  const catalog=Array.from({length:12},(_,i)=>mk(i));
  const modelChoices=catalog.slice(0,6);
  assert.equal(assembleIndependentVisualPortfolio(catalog,modelChoices).length,6,
    'old strict-architecture selector cannot prove palette variety before photos');
  const probe=assembleFormalPhotoProbePortfolio(catalog,modelChoices);
  assert.equal(probe.length,8,'same styling formula is legitimate for multiple formal outfits');
  const ids=probe.flatMap(l=>l.items.map(x=>x.id));
  assert.equal(new Set(ids).size,32,
    'each of eight photo reviews uses a completely different real product set');
  const thin=catalog.map((look,i)=>({
    ...look,items:look.items.map(item=>item.macroCategory==='outerwear'
      ? {...item,id:'one-shared-wool-blazer'}:item),
  }));
  assert.deepEqual(assembleFormalPhotoProbePortfolio(thin,thin.slice(0,6)),[],
    'no honest three-look product uniqueness when every outfit shares the same blazer');
});


test('formal photo rescue sends up to four NEW source-backed full outfits for independent second review, never inventing approvals',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Formal',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:2500000,currency:'UZS'},requiredIds:[]};
  let calls=0,judged=[];
  const result=await recommendFashionDeck({
    ...base,request,referenceBriefs:refs,
    selectDirectorFinalists:async({options})=>({
      status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1,
    }),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    photoRescueRemainingMs:()=>60000,
    visualCritic:async batch=>{
      calls++;judged.push(batch);
      return batch.map((look,i)=>{
        const jacket=(calls===1?['navy','grey','black','brown','beige','olive','navy','grey']:
          ['brown','olive','cream','black'])[i]||'brown';
        return admittedVisualVerdict(look,{
          referenceless:true,
          slotColors:{top:'white',outerwear:jacket,bottom:jacket,shoes:'black'},
          reject:calls===1&&i>=2,
        });
      });
    },
  });
  assert.equal(calls,2,'partial real primary review must trigger timeboxed second wave');
  assert.equal(judged[0].length,8);
  assert.ok(judged[1].length>=1&&judged[1].length<=4);
  assert.ok(judged[1].every(look=>!judged[0].some(other=>other.id===look.id)),
    'rescue sends NEW actual catalog outfits, not rejected first-wave reruns');
  assert.equal(result.diagnostics.modelFashionSelection.photoRescueAttempted,judged[1].length);
  assert.ok(result.diagnostics.visualReviewCoverage.attempted>=9);
  assert.ok(result.diagnostics.visualReviewCoverage.attempted<=12);
  assert.equal(result.diagnostics.visualReviewCoverage.fallbackUnreviewed,false);
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
  assert.ok(result.outfits.every(look=>Array.isArray(look.visualEvidence)),
    'every displayed recommendation passed the full independent NVIDIA verdict');
  assert.ok(result.outfits.length>=2&&result.outfits.length<=3,
    'only genuine quality and real inventory determine whether three are available');
});

test('staging Fashion Director photo rescue respects remaining deadline and never runs on a normal 50s budget',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Formal',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:2500000,currency:'UZS'},requiredIds:[]};
  let calls=0;
  const result=await recommendFashionDeck({...base,request,
    selectDirectorFinalists:async({options})=>({
      status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1,
    }),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    photoRescueRemainingMs:()=>12000,
    visualCritic:async batch=>{
      calls++;
      return batch.map((look,i)=>admittedVisualVerdict(look,{reject:i>=2}));
    },
  });
  assert.equal(calls,1,'no extra paid NVIDIA calls inside an unsafe deadline');
  assert.equal(result.diagnostics.modelFashionSelection.photoRescueAttempted,undefined);
  assert.ok(result.outfits.every(look=>Array.isArray(look.visualEvidence)));
});

test('formal photo rescue never reuses approved merchant SKUs or repeats judged candidates',()=>{
  const mk=(i,shared=false)=>({
    id:'r-look-'+i,fashion:{score:.90-i*.006},items:[
      garment('r-top-'+i,'White Formal Shirt','top','dress-shirt'),
      garment(shared?'same-formal-jacket':'r-blazer-'+i,'Navy Suit Blazer','outerwear','blazer'),
      garment('r-trouser-'+i,'Tailored Grey Trousers','bottom','tailored-trouser'),
      garment('r-shoes-'+i,'Leather Oxford Shoes','shoes','oxford'),
    ],
  });
  const pool=Array.from({length:10},(_,i)=>mk(i));
  const approved=[mk(100),mk(101)];
  const used=pool.slice(0,3);
  const rescue=chooseFormalPhotoRescueCandidates(pool,used,approved,[],4);
  assert.ok(rescue.length>=1&&rescue.length<=4);
  assert.ok(rescue.every(l=>!used.some(x=>x.id===l.id)));
  assert.ok(rescue.every(l=>!approved.some(a=>l.items.some(it=>
    a.items.some(ot=>ot.id===it.id)))));
});


test('real photo-approved Fashion Editor may REMOVE a redundant third without ever fabricating an outfit',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Formal',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:2500000,currency:'UZS'},requiredIds:[]};
  const common={...base,request,referenceBriefs:refs,
    selectDirectorFinalists:async({options})=>({
      status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1,
    }),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>batch.map((look,i)=>admittedVisualVerdict(look,{
      referenceless:true,
      slotColors:{top:i%2?'blue':'white',
        outerwear:['navy','grey','brown','olive','black','grey','brown','navy'][i],
        bottom:['navy','grey','brown','olive','grey','beige','brown','navy'][i],
        shoes:'black'},
    })),
  };
  const normal=await recommendFashionDeck(common);
  assert.ok(normal.outfits.length>=1);
  let aiCalled=0;
  const revised=await recommendFashionDeck({...common,
    selectPhotoApprovedPortfolio:async({looks,critiques,context})=>{
      aiCalled++;
      assert.ok(looks.length>=3,'fashion editor only sees already approved real looks');
      assert.equal(context.occasion,'formal');
      assert.ok(critiques.length>=looks.length);
      const index=looks.findIndex(x=>x.id===normal.outfits[0].id);
      assert.ok(index>=0,'a normal already verified outfit exists in the approved photo pool');
      return {status:'selected',tokens:['L'+String(index).padStart(2,'0')]};
    },
  });
  assert.equal(aiCalled,1);
  assert.equal(revised.outfits.length,1,
    'model can decline an unconvincing third even when numeric review permits three');
  assert.equal(revised.outfits[0].id,normal.outfits[0].id);
  assert.equal(revised.diagnostics.modelFashionSelection.photoEditorial.status,'applied');
  assert.ok(revised.outfits.every(x=>Array.isArray(x.visualEvidence)));
  assert.equal(revised.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
});

test('untrusted whole-deck photo editor cannot override original accepted verdicts with invented tokens',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Formal',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:2500000,currency:'UZS'},requiredIds:[]};
  const common={...base,request,referenceBriefs:refs,
    selectDirectorFinalists:async({options})=>({
      status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1,
    }),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>batch.map(c=>admittedVisualVerdict(c,{referenceless:true})),
  };
  const normal=await recommendFashionDeck(common);
  const spoofed=await recommendFashionDeck({...common,
    selectPhotoApprovedPortfolio:async()=>({
      status:'selected',tokens:['L99','L99','L99'],
    }),
  });
  assert.deepEqual(spoofed.outfits.map(x=>x.id),normal.outfits.map(x=>x.id),
    'injected/duplicate final tokens cannot alter a single original approved outfit');
  assert.equal(spoofed.diagnostics.modelFashionSelection.photoEditorial.status,'invalid_selection');
});


test('AI receives only independently NVIDIA-verified compatible WHOLE-DECK portfolio choices',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Formal',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:2500000,currency:'UZS'},requiredIds:[]};
  let menuSeen=null;
  const result=await recommendFashionDeck({...base,request,referenceBriefs:refs,
    selectDirectorFinalists:async({options})=>({
      status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1,
    }),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>batch.map((look,i)=>admittedVisualVerdict(look,{
      referenceless:true,
      slotColors:{top:i%2?'blue':'white',
        outerwear:['navy','grey','brown','olive','black','grey','brown','navy'][i],
        bottom:['navy','grey','brown','olive','grey','beige','brown','navy'][i],
        shoes:'black'},
    })),
    selectPhotoApprovedPortfolio:async({looks,critiques,portfolios})=>{
      assert.ok(looks.length>=3);
      assert.ok(critiques.length>=looks.length);
      menuSeen=portfolios;
      assert.ok(portfolios.length>=1);
      assert.ok(portfolios.length<=40,'bounded text model input with <=8 reviewed looks');
      assert.ok(portfolios.every(p=>p.orderedLooks.length===p.size));
      const firstTriple=portfolios.find(p=>p.size===3);
      if(firstTriple)return {status:'selected',tokens:firstTriple.orderedLooks};
      const firstPair=portfolios.find(p=>p.size===2);
      return {status:'selected',tokens:(firstPair||portfolios[0]).orderedLooks};
    },
  });
  assert.ok(menuSeen?.length);
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.status,'applied',
    'the model can select an actual verified ensemble without an invalid_combination');
  assert.ok(result.outfits.every(o=>Array.isArray(o.visualEvidence)));
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
  assert.equal(result.outfits.length,menuSeen[0].size,
    'editor picks the photographically verified complete portfolio as a whole');
});

test('whole-deck menu omits repeated merchandise even if independent individual photos are approved',()=>{
  const mk=(id,shared)=>({id,briefId:id,brief:{id,name:id},fashion:{score:.90},
    items:['top','outerwear','bottom','shoes'].map((slot,i)=>garment(
      shared&&slot==='outerwear'?'shared-blazer':id+'-'+slot,
      'Photographed Formal '+slot,slot,['dress-shirt','blazer','tailored-trouser','oxford'][i]))});
  const looks=[mk('a',true),mk('b',true),mk('c',false)];
  const critiques=looks.map(look=>admittedVisualVerdict({
    id:look.id,
    products:look.items.map(item=>({slot:item.macroCategory,name:item.name})),
  },{referenceless:true,slotColors:{top:'white',outerwear:'navy',bottom:'navy',shoes:'black'}}));
  const menus=verifiedPhotoEditorialPortfolios(looks,critiques,{
    requireNoProductReuse:true,minNovelty:0,
    minStyleFit:.72,minOccasionFit:.75,minFormalityFit:.70,
    requireDistinctArchitectures:false,
  });
  assert.ok(menus.every(p=>!(p.orderedLooks.includes('L00')&&p.orderedLooks.includes('L01'))),
    'two looks with the same physical blazer cannot appear in ANY AI-selectable menu');
});

test('real AI catalog SKU Composer creates entirely new 4-piece looks BEFORE hosted photo review',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:1400000,currency:'UZS'},requiredIds:[]};
  let composerCalls=0,oldSlateCalls=0,photos=[];
  const result=await recommendFashionDeck({
    ...base,request,
    referenceBriefs:refs,
    selectDirectorFinalists:async()=>{
      oldSlateCalls++;return {status:'timeout',tokens:[]};
    },
    selectCatalogCompositions:async({pool,layerRequired,outfitCount})=>{
      composerCalls++;
      assert.equal(outfitCount,6,'AI should autonomously audition six outfits for one eight-photo review');
      assert.ok(pool.length>=12,'model gets choices of real source-approved merchandise');
      const picked=[];
      for(let n=0;n<3;n++){
        const used=new Set(picked.flatMap(arr=>arr.map(x=>x.id)));
        const outfit=['top','outerwear','bottom','shoes'].map(slot=>
          pool.filter(p=>p.slot===slot&&
            !used.has(p.item.id)&&
            !picked.flat().some(x=>x.id===p.item.id))[n].item);
        assert.ok(outfit.every(Boolean));
        picked.push(outfit);
      }
      assert.ok(typeof layerRequired==='boolean');
      return {status:'composed',looks:picked,providerCalls:1};
    },
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      photos=batch;
      return batch.map(look=>admittedVisualVerdict(look));
    },
  });
  assert.equal(composerCalls,1);
  assert.equal(oldSlateCalls,0,'successful composition must replace merely picking prebuilt cards');
  assert.equal(result.diagnostics.modelFashionSelection.status,'composed');
  assert.ok(result.diagnostics.modelFashionSelection.chosen>=2);
  assert.ok(photos.some(look=>look.id.startsWith('s6_ai_')),
    'the DIRECT assembled real SKUs reach the actual whole-look photo reviewer');
  assert.ok(result.outfits.every(look=>
    photos.some(candidate=>candidate.id===look.id)),
    'no unreviewed compositional invention may enter the final cards');
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
});

test('catalog AI SKU Composer failing a new combination reverts to original safe slate',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:1400000,currency:'UZS'},requiredIds:[]};
  let oldSlateCalls=0;
  const result=await recommendFashionDeck({
    ...base,request,referenceBriefs:refs,
    selectDirectorFinalists:async({options})=>{
      oldSlateCalls++;return {status:'selected',
        tokens:options.slice(0,6).map(x=>x.token),providerCalls:1};
    },
    selectCatalogCompositions:async()=>({status:'provider_unavailable',looks:[]}),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>batch.map(look=>admittedVisualVerdict(look)),
  });
  assert.equal(oldSlateCalls,1,'outage must preserve existing fully authenticated generation path');
  assert.notEqual(result.diagnostics.retrievalMode,'source_verified_ai_first',
    'AI outage must restore the original full legacy fallback retrieval');
  assert.ok(result.outfits.length>=1);
  assert.ok(result.outfits.every(look=>Array.isArray(look.visualEvidence)));
  assert.ok(result.outfits.every(look=>!look.id.startsWith('s6_ai_')));
});


test('image-model rejection launches bounded SECOND AI SKU composition and real photo quality re-review, never a filler',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Casual',
    weather:{temp:22},optionalLayer:true,preferences:{},
    budget:{amount:2000000,currency:'UZS'},requiredIds:[]};
  let critiques=0,revisions=0,revisionIDs=[];
  const r=await recommendFashionDeck({...base,request,referenceBriefs:refs,
    selectDirectorFinalists:async({options})=>({
      status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1,
    }),
    // Primary model may be unavailable. The independent photo evidence
    // still feeds the second creative pass, not a rule-specific fallback.
    selectCatalogCompositions:async()=>({
      status:'provider_unavailable',looks:[],providerCalls:1,
    }),
    selectCatalogRescueCompositions:async({pool,critiqueFeedback})=>{
      revisions++;
      assert.ok(critiqueFeedback.reasons.length>0);
      assert.ok(critiqueFeedback.reasons.includes('model_veto'));
      assert.ok(critiqueFeedback.rejectedOutfits.length>0,
        'second director must receive what the photo critic actually saw');
      assert.equal(critiqueFeedback.rejectedOutfits[0].observations.shoes,
        'Photographed pointed shoe clashes with chunky knitted top');
      assert.equal(critiqueFeedback.rejectedOutfits[0].relationships[0].kind,'outfit');
      assert.ok(pool.length>=9,'new fashion alternatives remain from REAL source inventory');
      // Retry must design authentic FOUR-role source merchandise outfits.
      // A layer-less mock used to pass quality gates but fail publication.
      const outfits=Array.from({length:3},(_,i)=>['top','outerwear','bottom','shoes']
        .map(slot=>pool.filter(x=>x.slot===slot)[i]?.item));
      assert.ok(outfits.every(l=>l.length===4&&l.every(Boolean)),
        'rescue model needs four genuine source products, not a padded card');
      revisionIDs=outfits.flat().map(x=>x.id);
      return {status:'composed',looks:outfits,providerCalls:1};
    },
    photoRescueRemainingMs:()=>40000,
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      critiques++;
      if(critiques===1)return batch.map((look,i)=>
        admittedVisualVerdict(look,{reject:i>=1,
          slotObservations:{top:'Chunky loose knit on actual photo',
            bottom:'Tailored slim wool trousers from actual photo',
            shoes:'Photographed pointed shoe clashes with chunky knitted top'},
          relationships:[{kind:'outfit',slots:['top','shoes'],
            observation:'Chunky knitted texture overwhelms pointed shoe silhouette'}],
        }));
      return batch.map((look,i)=>admittedVisualVerdict(look,{
        slotColors:{top:['white','navy','cream'][i]||'white',
          bottom:['navy','beige','brown'][i]||'navy',
          shoes:['brown','black','tan'][i]||'brown'},
      }));
    },
  });
  assert.equal(revisions,1,'photo feedback must actually reach another AI composing real SKU looks');
  assert.equal(critiques,2,'a SECOND independent whole-look photo review must occur');
  assert.ok(r.diagnostics.modelFashionSelection.photoRevisionAttempted>0);
  assert.equal(r.diagnostics.modelFashionSelection.photoRevisionStatus,'composed');
  assert.ok(r.diagnostics.visualReviewCoverage.attempted>8);
  assert.equal(r.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
  assert.ok(r.outfits.every(l=>Array.isArray(l.visualEvidence)));
  assert.ok(r.outfits.every(l=>l.items.every(x=>x.isShopItem)));
  assert.ok(revisionIDs.length>=9);
});

test('ZERO of eight actual-photo approvals triggers a NEW unseen-source creative fashion studio, not silent empty-deck abandonment',async()=>{
  const slots=['top','outerwear','bottom','shoes'];
  const family=[
    ['dress-shirt','fine-knit','polo','shirt','merino-crew','turtleneck'],
    ['blazer','coat','cardigan','overshirt','wool-jacket','suede-jacket'],
    ['tailored-trouser','chino','pleated-trouser','wide-trouser','wool-trouser','relaxed-chino'],
    ['oxford','derby','loafer','chelsea-boot','monk','suede-loafer'],
  ];
  const catalog=slots.flatMap((slot,j)=>Array.from({length:29},(_,i)=>
    garment('new-after-zero-'+slot+'-'+i,
      ['Cream','Navy','Brown','Olive','Grey','Stone'][i%6]+ ' real photo source '+slot+' '+i,
      slot,family[j][i%6])));
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:18},optionalLayer:false,preferences:{},requiredIds:[],
    budget:{amount:3000000,currency:'UZS'}};
  let photoRounds=0,artistCalls=0,firstPoolIds=new Set();
  const actualApproved=new Set();
  const result=await recommendFashionDeck({...base,request,catalog,referenceBriefs:refs,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    selectCatalogCompositions:async({pool,parallel})=>{
      assert.equal(parallel,true,'the 8-look audition begins before slow ranker retrieval');
      firstPoolIds=new Set(pool.map(x=>x.item.id));
      assert.ok(slots.every(slot=>pool.filter(x=>x.slot===slot).length>=8));
      return {status:'composed',looks:Array.from({length:8},(_,i)=>
        slots.map(slot=>pool.filter(x=>x.slot===slot)[i].item)),
        providerCalls:2,providerFamily:'nemotron_plus_kimi_parallel'};
    },
    selectCatalogRescueCompositions:async({pool,critiqueFeedback})=>{
      artistCalls++;
      assert.equal(critiqueFeedback.approvedArchitectures.length,0,
        'a wholly rejected portfolio contains no falsely approved design');
      assert.ok(critiqueFeedback.reasons.includes('model_veto'),
        'the real independent photographic negative verdict is preserved');
      assert.ok(critiqueFeedback.rejectedOutfits.length>=1);
      assert.equal(critiqueFeedback.rejectedOutfits[0].observations.top,
        'Photo-proven unbalanced layer and top garment proportion');
      assert.ok(slots.every(slot=>pool.filter(x=>x.slot===slot).length>=3));
      assert.ok(pool.every(x=>!firstPoolIds.has(x.item.id)),
        'new independent artist must see ORIGINAL source garments never considered initially');
      return {status:'composed',looks:Array.from({length:3},(_,i)=>
        slots.map(slot=>pool.filter(x=>x.slot===slot)[i].item)),
        providerCalls:1,providerFamily:'cross_lab_kimi'};
    },
    photoRescueRemainingMs:()=>34000,
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      photoRounds++;
      const data=batch.map(x=>admittedVisualVerdict(x,{
        reject:photoRounds===1,
        slotObservations:{top:'Photo-proven unbalanced layer and top garment proportion'},
        relationships:[{kind:'outfit',slots:['top','outerwear'],
          observation:'Photographed garment volumes overwhelm each other'}],
      }));
      if(photoRounds===2)for(const row of data)actualApproved.add(row.candidateId);
      return data;
    },
  });
  assert.equal(photoRounds,2,
    'when every original JPEG fails, a new independent photo review MUST run');
  assert.equal(artistCalls,1,'zero independently approved looks is a creative failure, not a silent terminal case');
  assert.equal(result.diagnostics.modelFashionSelection.photoRevisionInventory,'unseen_source_skus');
  assert.equal(result.diagnostics.modelFashionSelection.photoRevisionStatus,'composed');
  assert.ok(result.diagnostics.modelFashionSelection.photoRevisionAttempted>=1);
  assert.ok(result.outfits.length>=1&&result.outfits.length<=3);
  assert.ok(result.outfits.every(x=>actualApproved.has(x.id)));
  assert.ok(result.outfits.every(x=>x.items.length===4&&
    x.items.every(it=>it.isShopItem&&!!it.shopUrl)));
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0,
    'no unapproved 3rd card, no weakened quality floor or synthetic merchandise');
});

test('visual feedback second AI wave never runs inside inadequate remaining staging deadline',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Casual',
    weather:{temp:22},optionalLayer:true,preferences:{},
    budget:{amount:2000000,currency:'UZS'},requiredIds:[]};
  let reviews=0;
  const r=await recommendFashionDeck({...base,request,referenceBriefs:refs,
    selectDirectorFinalists:async({options})=>({
      status:'selected',tokens:options.slice(0,6).map(x=>x.token),providerCalls:1,
    }),
    selectCatalogCompositions:async()=>({status:'provider_unavailable'}),
    selectCatalogRescueCompositions:async()=>assert.fail('must not pay for extra inference at 12s'),
    photoRescueRemainingMs:()=>12000,
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      reviews++;
      return batch.map((x,i)=>admittedVisualVerdict(x,{reject:i>=1}));
    },
  });
  assert.equal(reviews,1);
  assert.equal(r.diagnostics.modelFashionSelection.photoRevisionStatus,undefined);
  assert.equal(r.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
  assert.ok(r.outfits.every(o=>Array.isArray(o.visualEvidence)));
});

test('parallel catalogue-first fashion AI starts BEFORE prebuilt look retrieval and remains source-verified',async()=>{
  const extraCatalog=[
    ...products,
    ...Array.from({length:4},(_,i)=>garment('new-oxford-'+i,
      ['White','Ice blue','Sage','Ivory'][i]+' Premium Cotton Oxford Shirt',
      'top','shirt')),
    ...Array.from({length:4},(_,i)=>garment('new-pleated-'+i,
      ['Stone','Olive','Chocolate','Sand'][i]+' Tailored Pleated Trousers',
      'bottom','tailored-trouser')),
    ...Array.from({length:4},(_,i)=>garment('new-loafer-'+i,
      ['Brown','Black','Tan','Suede'][i]+' Penny Leather Loafers',
      'shoes','loafer')),
    ...Array.from({length:4},(_,i)=>garment('new-layer-'+i,
      ['Navy','Grey','Taupe','Black'][i]+' Italian Wool Blazer',
      'outerwear','blazer')),
  ];
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:20},optionalLayer:true,preferences:{},
    budget:{amount:1800000,currency:'UZS'},requiredIds:[]};
  let firstGate=false,initialStarts=0,parallel=false,photoReviewed=[];
  const result=await recommendFashionDeck({
    ...base,request,catalog:extraCatalog,referenceBriefs:refs,
    hardGate:async()=>{firstGate=true;return {ok:true};},
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    selectCatalogCompositions:async({pool,parallel:isParallel,outfitCount})=>{
      initialStarts++;
      parallel=isParallel;
      assert.equal(isParallel,true,
        'AI sees real source items BEFORE the slower preassembled outfit ranker');
      assert.equal(firstGate,false,
        'the first model decision starts before ranker ever verifies whole looks');
      assert.equal(outfitCount,6);
      assert.ok(['top','bottom','shoes'].every(slot=>
        pool.filter(item=>item.slot===slot).length>=6));
      assert.ok(pool.length>=24);
      const chosen=[];
      for(let i=0;i<6;i++){
        const items=['top','bottom','shoes'].map(slot=>pool.filter(p=>p.slot===slot)[i].item);
        if(pool.filter(p=>p.slot==='outerwear').length>=6)
          items.push(pool.filter(p=>p.slot==='outerwear')[i].item);
        chosen.push(items);
      }
      return {status:'composed',looks:chosen,providerCalls:1};
    },
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      photoReviewed=batch;
      return batch.map(look=>admittedVisualVerdict(look));
    },
  });
  assert.equal(initialStarts,1,'one bounded early model call, not a sequential ranker retry');
  assert.equal(parallel,true);
  assert.equal(result.diagnostics.modelFashionSelection.skuCompositionReceipt.parallel,true);
  assert.equal(result.diagnostics.modelFashionSelection.skuCompositionReceipt.status,'composed');
  assert.equal(result.diagnostics.retrievalMode,'source_verified_ai_first',
    'successful AI-only design skips the expensive ranker entirely');
  assert.equal(result.diagnostics.modelFashionSelection.skuCompositionReceipt.retrievalSkipped,true);
  assert.ok(photoReviewed.some(look=>look.id.startsWith('s6_ai_')),
    'source-verified early AI combinations must reach independent actual photo admission');
  assert.ok(result.outfits.every(look=>photoReviewed.some(x=>x.id===look.id)));
  assert.ok(result.outfits.every(look=>look.items.every(item=>item.isShopItem===true)));
});

test('catalog four-item request requires a genuine photographed outer layer in every outfit',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:18},optionalLayer:false,
    preferences:{},requiredIds:[],
    budget:{amount:2100000,currency:'UZS'}};
  const result=await recommendFashionDeck({
    ...base,request,referenceBriefs:refs,
    visualDeckReview:true,
    canJudgeOutfit:async()=>true,
    visualCritic:async batch=>batch.map(look=>admittedVisualVerdict(look)),
  });
  assert.ok(result.outfits.length>=1,
    'a wardrobe with real wool blazers can fulfill four-item Work styling');
  assert.ok(result.outfits.every(o=>o.items.length===4));
  assert.ok(result.outfits.every(o=>
    ['top','outerwear','bottom','shoes'].every(slot=>
      o.items.filter(item=>item.macroCategory===slot).length===1)));
  assert.ok(result.outfits.every(o=>o.visualEvidence?.length>=0));
});

test('slow but valid source-SKU AI response is received BEFORE legacy CPU-heavy retrieval can starve its timer',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:17},optionalLayer:false,preferences:{},
    budget:{amount:2500000,currency:'UZS'},requiredIds:[]};
  const expanded=[
    ...products,
    garment('extra-oxford-six','White Oxford shirt','top','shirt'),
    garment('extra-trouser-six','Olive tailored trousers','bottom','tailored-trouser'),
    garment('extra-loafer-six','Brown sleek leather loafer','shoes','loafer'),
    ...Array.from({length:6},(_,i)=>garment('additional-layer-'+i,
      'Wool tailored layer '+i,'outerwear','blazer')),
  ];
  let designerDone=false,gateBeforeDesigner=false,vision=[];
  const result=await recommendFashionDeck({...base,request,catalog:expanded,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    hardGate:async()=>{
      if(!designerDone)gateBeforeDesigner=true;
      return {ok:true};
    },
    selectCatalogCompositions:async({pool,parallel,layerRequired})=>{
      assert.equal(parallel,true);
      assert.equal(layerRequired,true,'four-item owner contract remains mandatory');
      await new Promise(resolve=>setTimeout(resolve,35));
      designerDone=true;
      const picks=Array.from({length:6},(_,i)=>
        ['top','outerwear','bottom','shoes']
          .map(slot=>pool.filter(item=>item.slot===slot)[i].item));
      return {status:'composed',looks:picks,providerCalls:1};
    },
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async items=>{vision=items;return items.map(x=>admittedVisualVerdict(x));},
  });
  assert.equal(designerDone,true);
  assert.equal(gateBeforeDesigner,false,
    'CPU-bound legacy retrieval must NOT starve a live fashion model network response');
  assert.equal(result.diagnostics.retrievalMode,'source_verified_ai_first');
  assert.ok(vision.length>=3);
  assert.ok(vision.every(x=>x.products.length===4));
});

test('real visual editor missing-direction feedback triggers NEW AI SKU compositions with second independent PHOTO approval',async()=>{
  const expanded=['top','outerwear','bottom','shoes'].flatMap((slot,j)=>
    Array.from({length:12},(_,i)=>garment('editor-photo-'+slot+'-'+i,
      ['Structured cotton poplin','Suede tailored layer','Relaxed wool pleats',
        'Soft leather designer shoe'][j]+' '+i,
      slot,[
        ['shirt','polo','turtleneck','oxford','merino-crew','knit-polo'],
        ['blazer','cardigan','suede-jacket','overshirt','coat','wool-jacket'],
        ['tailored-trouser','chino','pleated-trouser','wide-trouser','wool-trouser','relaxed-chino'],
        ['loafer','derby','chelsea-boot','oxford','suede-loafer','minimal-sneaker'],
      ][j][i%6])));
  const request={sourceMode:'catalog',style:'classic',occasion:'Date night',
    weather:{temp:16},optionalLayer:false,preferences:{},requiredIds:[],
    budget:{amount:3000000,currency:'UZS'}};
  let visionWaves=0,editorCalls=0,revisionCalls=0,realImageApprovedIds=[];
  const result=await recommendFashionDeck({
    ...base,request,catalog:expanded,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    selectCatalogCompositions:async({pool,parallel,outfitCount})=>{
      assert.equal(parallel,true);
      assert.equal(outfitCount,6);
      return {status:'composed',looks:Array.from({length:6},(_,i)=>
        ['top','outerwear','bottom','shoes']
          .map(slot=>pool.filter(p=>p.slot===slot)[i].item)),
        providerCalls:1};
    },
    selectCatalogRescueCompositions:async({pool,critiqueFeedback,layerRequired})=>{
      revisionCalls++;
      assert.equal(layerRequired,true);
      assert.match(critiqueFeedback.editorPhotoGap,/suede.*relaxed/i);
      assert.ok(Array.isArray(critiqueFeedback.approvedArchitectures));
      assert.ok(pool.length>=12);
      return {status:'composed',looks:Array.from({length:3},(_,i)=>
        ['top','outerwear','bottom','shoes']
          .map(slot=>pool.filter(p=>p.slot===slot)[i].item)),
        providerCalls:1};
    },
    photoRescueRemainingMs:()=>40000,
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      visionWaves++;
      const verdicts=batch.map((look,i)=>admittedVisualVerdict(look,{
        slotColors:{top:['white','navy','beige'][i%3],
          outerwear:['brown','navy','olive'][i%3],
          bottom:['grey','beige','brown'][i%3],shoes:'black'},
      }));
      realImageApprovedIds.push(...verdicts.filter(x=>x.reject===false)
        .map(x=>x.candidateId));
      return verdicts;
    },
    selectPhotoApprovedPortfolio:async({looks,portfolios})=>{
      editorCalls++;
      assert.ok(portfolios.length>0);
      if(editorCalls===1){
        const pair=portfolios.find(p=>p.size===2);
        assert.ok(pair,'the first editor can omit near-clone third');
        return {status:'selected',tokens:pair.orderedLooks,
          creativeGap:'Use a suede outer layer and relaxed trouser silhouette instead of repetitive formal tailoring'};
      }
      const fresh=looks.filter(x=>x.id.startsWith('s6_ai_'));
      assert.ok(fresh.length>=3);
      const triple=portfolios.find(p=>p.size===3&&p.orderedLooks.some(
        token=>looks[Number(token.slice(1))]?.items.some(it=>
          Number(it.id.split('-').at(-1))>=6)));
      assert.ok(triple,'the final editor should see independently approved NEW source SKU garments');
      return {status:'selected',tokens:triple.orderedLooks};
    },
  });
  assert.equal(revisionCalls,1,'photo-observed missing style must reach a fresh AI composition');
  assert.equal(visionWaves,2,'new clothes MUST receive a second independent real-photo critique');
  assert.equal(editorCalls,2,'original and second photo-approved collections are both curated');
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.feedbackRevision,'applied');
  assert.ok(result.outfits.length>=2);
  assert.ok(result.outfits.every(x=>realImageApprovedIds.includes(x.id)));
  assert.ok(result.outfits.every(x=>x.items.length===4&&x.items.every(y=>y.isShopItem)));
  assert.ok(result.outfits.flatMap(x=>x.items).every(y=>!!y.shopUrl));
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
});

test('failed second visual editorial AI never replaces previously photo-approved outfits',async()=>{
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:18},optionalLayer:false,preferences:{},
    budget:{amount:2500000,currency:'UZS'},requiredIds:[]};
  const expanded=['top','outerwear','bottom','shoes'].flatMap((slot,j)=>
    Array.from({length:9},(_,i)=>garment('safe-'+slot+'-'+i,
      'Real source category '+slot+' '+i,slot,
      [
        ['shirt','polo','turtleneck','oxford','merino-crew','knit-polo'],
        ['blazer','cardigan','suede-jacket','overshirt','coat','wool-jacket'],
        ['tailored-trouser','chino','pleated-trouser','wide-trouser','wool-trouser','relaxed-chino'],
        ['loafer','derby','chelsea-boot','oxford','suede-loafer','minimal-sneaker'],
      ][j][i%6])));
  const common={...base,request,catalog:expanded,referenceBriefs:refs,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    selectCatalogCompositions:async({pool})=>({
      status:'composed',looks:Array.from({length:6},(_,i)=>
        ['top','outerwear','bottom','shoes'].map(slot=>
          pool.filter(p=>p.slot===slot)[i].item)),providerCalls:1,
    }),
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>batch.map(x=>admittedVisualVerdict(x)),
    selectPhotoApprovedPortfolio:async({portfolios})=>{
      const pair=portfolios.find(p=>p.size===2);
      return {status:'selected',tokens:pair.orderedLooks,
        creativeGap:'Consider a genuinely different relaxed suede weekend-tailoring silhouette'};
    },
    photoRescueRemainingMs:()=>40000,
  };
  const baseline=await recommendFashionDeck({
    ...common,selectCatalogRescueCompositions:undefined});
  let calls=0;
  const rejected=await recommendFashionDeck({
    ...common,
    selectCatalogRescueCompositions:async()=>{
      calls++;return {status:'provider_unavailable',looks:[],providerCalls:1};
    },
  });
  assert.equal(calls,1);
  assert.deepEqual(rejected.outfits.map(x=>x.id),baseline.outfits.map(x=>x.id));
  assert.equal(rejected.diagnostics.modelFashionSelection.photoEditorial.feedbackRevision,'attempted');
  assert.equal(rejected.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
});

test('visual editorial revision cannot display a newly rejected or unlicensed fourth-product look',async()=>{
  const slots=['top','outerwear','bottom','shoes'];
  const variants=[
    ['oxford','knit-polo','shirt','turtleneck','merino-crew','linen-shirt'],
    ['blazer','cardigan','suede-jacket','overshirt','wool-coat','linen-blazer'],
    ['pleated-trouser','chino','tailored-trouser','wide-trouser','wool-trouser','relaxed-chino'],
    ['loafer','derby','chelsea-boot','oxford','suede-loafer','minimal-sneaker'],
  ];
  const catalog=slots.flatMap((slot,j)=>Array.from({length:10},(_,i)=>
    garment('no-padding-'+slot+'-'+i,'Licensed source garment '+i,
      slot,variants[j][i%6])));
  const request={sourceMode:'catalog',style:'classic',occasion:'Date night',
    weather:{temp:18},optionalLayer:false,preferences:{},requiredIds:[],
    budget:{amount:3000000,currency:'UZS'}};
  let photos=0,editors=0,revisions=0;
  const result=await recommendFashionDeck({
    ...base,request,catalog,referenceBriefs:refs,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    selectCatalogCompositions:async({pool})=>({
      status:'composed',looks:Array.from({length:6},(_,i)=>
        slots.map(slot=>pool.filter(p=>p.slot===slot)[i].item)),providerCalls:1,
    }),
    selectCatalogRescueCompositions:async({pool,critiqueFeedback})=>{
      revisions++;
      assert.match(critiqueFeedback.editorPhotoGap,/soft.*suede/i);
      return {status:'composed',looks:Array.from({length:3},(_,i)=>
        slots.map(slot=>pool.filter(p=>p.slot===slot)[i].item)),providerCalls:1};
    },
    photoRescueRemainingMs:()=>40000,
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      photos++;
      return batch.map((x,i)=>admittedVisualVerdict(x,{
        reject:photos===2,
        slotColors:{top:['white','blue','grey'][i%3],
          outerwear:['navy','brown','olive'][i%3],
          bottom:['grey','stone','brown'][i%3],shoes:'black'},
      }));
    },
    selectPhotoApprovedPortfolio:async({portfolios})=>{
      editors++;
      return {status:'selected',
        tokens:portfolios.find(p=>p.size===2)?.orderedLooks||[],
        creativeGap:'Build a soft suede outerwear alternative with relaxed tailored trousers'};
    },
  });
  assert.equal(revisions,1);
  assert.equal(photos,2,'new proposals must be photographed and independently judged');
  assert.equal(editors,1,'no second editor sees unsupported rejected looks');
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.feedbackRevision,'attempted');
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.feedbackRevisionApproved,0);
  assert.equal(result.outfits.length,2,'previously judged pair survives new photo rejection');
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
});

test('two real PHOTO approvals still activate portfolio fashion judgment and its NEW AI creative direction',async()=>{
  const slots=['top','outerwear','bottom','shoes'];
  const roles=[
    ['shirt','polo','turtleneck','oxford','merino-crew','knit-polo'],
    ['blazer','cardigan','suede-jacket','overshirt','coat','wool-jacket'],
    ['tailored-trouser','chino','pleated-trouser','wide-trouser','wool-trouser','relaxed-chino'],
    ['loafer','derby','chelsea-boot','oxford','suede-loafer','minimal-sneaker'],
  ];
  const catalog=slots.flatMap((slot,j)=>Array.from({length:24},(_,i)=>
    garment('two-approvals-'+slot+'-'+i,
      ['Fine shirt','Textured jacket','Tailored trouser','Leather footwear'][j]+' '+i,
      slot,roles[j][i%6])));
  const request={sourceMode:'catalog',style:'classic',occasion:'Work',
    weather:{temp:16},optionalLayer:false,preferences:{},requiredIds:[],
    excludedIds:['two-approvals-top-23'],
    budget:{amount:3000000,currency:'UZS'}};
  let photoWaves=0,editorCalls=0,composerRescues=0;
  const firstArtistProducts=new Set();
  const photoApproved=new Set();
  const result=await recommendFashionDeck({
    ...base,request,catalog,
    selectDirectorFinalists:async()=>({status:'timeout',tokens:[]}),
    selectCatalogCompositions:async({pool})=>{
      for(const p of pool)firstArtistProducts.add(p.item.id);
      return {
      status:'composed',
      looks:Array.from({length:6},(_,i)=>
        slots.map(slot=>pool.filter(p=>p.slot===slot)[i].item)),
      providerCalls:1,
    };},
    selectCatalogRescueCompositions:async({pool,critiqueFeedback})=>{
      composerRescues++;
      if(!critiqueFeedback.approvedPhotoEvidence){
        // The EXISTING first-vision correction could not help. The
        // NEW whole-collection PHOTO editor must still review two.
        return {status:'provider_unavailable',looks:[],providerCalls:1};
      }
      assert.equal(critiqueFeedback.editorPhotoGap,undefined,
        'real photo editor can omit optional free-text despite seeing JPEGs');
      assert.equal(critiqueFeedback.approvedPhotoEvidence.length,2);
      assert.ok(pool.length>=12);
      assert.ok(pool.every(p=>!firstArtistProducts.has(p.item.id)),
        'the creative correction must get INVENTORY never seen by the first AI');
      assert.ok(!pool.some(p=>p.item.id==='two-approvals-top-23'),
        'owner-excluded SKU is never shown to an AI in the discovery fallback');
      assert.ok(['top','outerwear','bottom','shoes'].every(slot=>
        pool.some(p=>p.slot===slot)));
      assert.ok(critiqueFeedback.approvedPhotoEvidence.some(photo=>
        photo.observations?.outerwear&&photo.colors?.top));
      assert.deepEqual(critiqueFeedback.approvedArchitectures.length,2);
      return {status:'composed',looks:Array.from({length:3},(_,i)=>
        slots.map((slot,j)=>
          pool.filter(p=>p.slot===slot)[(i+j)%6].item)),providerCalls:1};
    },
    photoRescueRemainingMs:()=>41000,
    visualDeckReview:true,canJudgeOutfit:async()=>true,
    visualCritic:async batch=>{
      photoWaves++;
      const verdicts=batch.map((look,i)=>admittedVisualVerdict(look,{
        reject:photoWaves===1&&i>=2,
        slotColors:{top:['cream','sky blue','stone'][i%3],
          outerwear:['navy','brown','olive'][i%3],
          bottom:['grey','beige','charcoal'][i%3],shoes:'brown'},
        slotObservations:{top:'Lightweight classic textured cotton upper',
          outerwear:'Structured dark tailored layer with pronounced shoulder',
          bottom:'Gracefully draped tailored trouser line',
          shoes:'Fine leather shoe with streamlined understated profile'},
        relationships:[{kind:'outfit',slots:['top','outerwear'],
          observation:'The sharply structured jacket sits above a soft shirting texture'}],
      }));
      for(const v of verdicts)if(!v.reject)photoApproved.add(v.candidateId);
      return verdicts;
    },
    selectPhotoApprovedPortfolio:async({looks,portfolios})=>{
      editorCalls++;
      assert.ok(portfolios.every(p=>p.size<=3));
      if(editorCalls===1){
        assert.equal(looks.length,2,'initial real VLM passed ONLY two of six');
        const pair=portfolios.find(p=>p.size===2);
        assert.ok(pair,'both original judged looks form a feasible pair');
        return {status:'selected',tokens:pair.orderedLooks,
          visualJury:'applied',visualMediaStatus:'ready'};
          // The REAL hosted 120B Vision model often omits the optional
          // missingFashionDirection even when its valid F-token is applied.
          // This case must still trigger an autonomous new design based
          // on the original independently photographed observations.
      }
      assert.ok(looks.length>=3,'second editor must inspect NEW photo-judged source looks');
      const triple=portfolios.find(p=>p.size===3&&p.orderedLooks.some(
        token=>Number(token.slice(1))>=2));
      assert.ok(triple,'new photographed garment must form a feasible different three-look portfolio');
      return {status:'selected',tokens:triple.orderedLooks};
    },
  });
  assert.equal(photoWaves,2,
    'new artist-created proposals require a real independent SECOND PHOTO verdict');
  assert.equal(editorCalls,2,
    'photo editor must work on initial TWO approved looks AND re-curate after creative correction');
  assert.equal(composerRescues,2,
    'the second composer call is creatively grounded in missing whole-deck direction');
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.feedbackRevision,'applied');
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.feedbackSource,
    'approved_photo_evidence');
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.feedbackInventory,
    'unseen_source_skus',
    'a brand new untouched inventory pool must make the second creative AI independent');
  assert.equal(result.outfits.length,3);
  assert.ok(result.outfits.every(x=>photoApproved.has(x.id)));
  assert.ok(result.outfits.every(x=>x.items.length===4));
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded,0);
});

test('real catalog PHOTO audition admits only four distinct source merchandise roles',()=>{
  const complete={
    items:['top','outerwear','bottom','shoes'].map((slot,i)=>
      garment('audition-item-'+i,'source authenticated garment',slot,'test')),
  };
  assert.equal(eligibleCatalogFourItemPhotoCandidate(complete),true);
  assert.equal(eligibleCatalogFourItemPhotoCandidate({
    items:complete.items.filter(item=>item.macroCategory!=='outerwear'),
  }),false,'the optional layer cannot consume a paid photo review then be dropped');
  assert.equal(eligibleCatalogFourItemPhotoCandidate({
    items:[...complete.items.slice(0,3),{...complete.items[3],macroCategory:'top'}],
  }),false,'four SKU count is not four garment roles');
  assert.equal(eligibleCatalogFourItemPhotoCandidate({
    items:[...complete.items.slice(0,3),{...complete.items[3],id:complete.items[0].id}],
  }),false,'one source product cannot occupy two roles');
  assert.equal(eligibleCatalogFourItemPhotoCandidate({
    items:[...complete.items.slice(0,3),{...complete.items[3],isShopItem:false}],
  }),false,'invented items cannot masquerade as a merchant catalog SKU');
});

test('multimodal visual jury narrowing below 3 looks restores best verified 3-look triple when eligibleTriples > 0', async () => {
  const slots = ['top', 'outerwear', 'bottom', 'shoes'];
  const subtypes = [
    ['dress-shirt', 'shirt', 'polo', 'fine-knit', 'shirt', 'polo'],
    ['blazer', 'cardigan', 'coat', 'overshirt', 'jacket', 'blazer'],
    ['tailored-trouser', 'chino', 'trouser', 'tailored-trouser', 'chino', 'trouser'],
    ['oxford', 'loafer', 'derby', 'chelsea', 'oxford', 'loafer'],
  ];
  const colors = ['white', 'navy', 'grey', 'olive', 'cream', 'charcoal'];
  const catalog = slots.flatMap((slot, j) =>
    Array.from({ length: 8 }, (_, i) => ({
      ...garment(`triple-restore-${slot}-${i}`, `${colors[i % colors.length]} ${subtypes[j][i % 6]} ${i}`, slot, subtypes[j][i % 6]),
      color: colors[i % colors.length],
    })),
  );
  const request = {
    sourceMode: 'catalog',
    style: 'classic',
    occasion: 'Work',
    weather: { temp: 16 },
    optionalLayer: false,
    preferences: {},
    requiredIds: [],
    budget: { amount: 3000000, currency: 'UZS' },
  };
  const result = await recommendFashionDeck({
    ...base,
    request,
    catalog,
    referenceBriefs: refs,
    selectDirectorFinalists: async () => ({ status: 'timeout', tokens: [] }),
    selectCatalogCompositions: async ({ pool }) => ({
      status: 'composed',
      looks: Array.from({ length: 6 }, (_, i) =>
        slots.map((slot) => pool.filter((p) => p.slot === slot)[i].item),
      ),
      providerCalls: 1,
    }),
    selectCatalogRescueCompositions: async () => ({ status: 'provider_unavailable', looks: [], providerCalls: 1 }),
    photoRescueRemainingMs: () => 40000,
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    visualCritic: async (batch) =>
      batch.map((look, i) =>
        admittedVisualVerdict(look, {
          referenceless: true,
          slotColors: {
            top: ['white', 'sky', 'cream', 'grey', 'blue', 'white'][i % 6],
            outerwear: ['navy', 'charcoal', 'olive', 'brown', 'grey', 'black'][i % 6],
            bottom: ['grey', 'navy', 'beige', 'charcoal', 'olive', 'grey'][i % 6],
            shoes: ['black', 'brown', 'burgundy', 'black', 'brown', 'black'][i % 6],
          },
        }),
      ),
    selectPhotoApprovedPortfolio: async ({ portfolios }) => {
      const triple = portfolios.find((p) => p.size === 3);
      assert.ok(triple, 'expected at least one verified 3-look triple');
      const pair = portfolios.find((p) => p.size === 2);
      assert.ok(pair, 'expected a 2-look pair');
      return {
        status: 'selected',
        tokens: pair.orderedLooks,
        visualJury: 'applied',
        visualMediaStatus: 'ready',
        independentJury: 'narrowed',
      };
    },
  });

  assert.equal(result.outfits.length, 3, 'restores full 3-look verified triple when multimodal jury narrowed with eligibleTriples > 0');
  assert.equal(result.diagnostics.modelFashionSelection.photoEditorial.restoredVerifiedTriple, true);
  assert.equal(result.diagnostics.visualReviewCoverage.unreviewedFillAdded, 0);
  assert.ok(result.outfits.every((o) => Array.isArray(o.visualEvidence)));
});

test('warm-weather sparse outerwear still invokes AI SKU composer via per-direction unifiedPool quorum (>=3/slot)', async () => {
  const slots = ['top', 'outerwear', 'bottom', 'shoes'];
  const catalog = [
    ...Array.from({ length: 8 }, (_, i) => garment(`warm-top-${i}`, `linen polo ${i}`, 'top', 'polo')),
    ...Array.from({ length: 4 }, (_, i) => garment(`warm-outer-${i}`, `linen overshirt ${i}`, 'outerwear', 'overshirt')),
    ...Array.from({ length: 8 }, (_, i) => garment(`warm-bottom-${i}`, `chino trouser ${i}`, 'bottom', 'chino')),
    ...Array.from({ length: 8 }, (_, i) => garment(`warm-shoes-${i}`, `suede loafer ${i}`, 'shoes', 'loafer')),
  ];
  let composerCalled = 0;
  const result = await recommendFashionDeck({
    ...base,
    request: {
      sourceMode: 'catalog',
      style: 'smart_casual',
      occasion: 'Weekend',
      weather: { temp: 31 },
      optionalLayer: false,
      preferences: {},
      requiredIds: [],
      budget: { amount: 3000000, currency: 'UZS' },
    },
    catalog,
    referenceBriefs: refs,
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    visualCritic: async (batch) => batch.map((look) => admittedVisualVerdict(look, { referenceless: true })),
    selectDirectorFinalists: async () => ({ status: 'timeout', tokens: [] }),
    selectCatalogCompositions: async ({ pool, perDirectionPools }) => {
      composerCalled++;
      const src = perDirectionPools?.unifiedPool?.length ? perDirectionPools.unifiedPool : pool;
      return {
        status: 'composed',
        looks: Array.from({ length: 3 }, (_, i) =>
          slots.map((slot) => src.filter((p) => p.slot === slot)[i % src.filter((p) => p.slot === slot).length].item),
        ),
        providerCalls: 1,
      };
    },
  });
  assert.equal(composerCalled, 1, 'composer quorum passes with 4 warm-weather outerwear items via unifiedPool >=3/slot');
  assert.ok(result.outfits.length >= 1);
});

test('fastVisualMode pre-renders 1024x1024 boards in parallel, rescues a cropped-photo defect via surgical 1-slot swap to 3/3, and skips slow legacy recomposition', async () => {
  const slots = ['top', 'outerwear', 'bottom', 'shoes'];
  const catalog = [
    garment('cuff-cropped-shirt', 'White Poplin Dress Shirt', 'top', 'dress-shirt', { color: 'white' }),
    garment('clean-white-shirt', 'Crisp White Cotton Dress Shirt', 'top', 'dress-shirt', { color: 'white' }),
    garment('top-sky', 'Sky Blue Oxford Shirt', 'top', 'shirt', { color: 'blue' }),
    garment('top-cream', 'Cream Merino Knit Polo', 'top', 'polo', { color: 'cream' }),
    garment('top-ivory', 'Ivory Fine Knit Sweater', 'top', 'fine-knit', { color: 'ivory' }),
    garment('outer-navy', 'Navy Structured Wool Blazer', 'outerwear', 'blazer', { color: 'navy' }),
    garment('outer-olive', 'Olive Merino Cardigan', 'outerwear', 'cardigan', { color: 'olive' }),
    garment('outer-camel', 'Camel Wool Overcoat', 'outerwear', 'coat', { color: 'camel' }),
    garment('outer-taupe', 'Taupe Suede Overshirt', 'outerwear', 'overshirt', { color: 'beige' }),
    garment('bottom-charcoal', 'Charcoal Pleated Wool Trousers', 'bottom', 'tailored-trouser', { color: 'charcoal' }),
    garment('bottom-sand', 'Sand Cotton Chinos', 'bottom', 'chino', { color: 'beige' }),
    garment('bottom-navy', 'Navy Worsted Dress Trousers', 'bottom', 'trouser', { color: 'navy' }),
    garment('bottom-olive', 'Olive Tailored Chinos', 'bottom', 'chino', { color: 'olive' }),
    garment('shoes-oxford', 'Dark Brown Leather Oxfords', 'shoes', 'oxford', { color: 'brown' }),
    garment('shoes-loafer', 'Cognac Suede Loafers', 'shoes', 'loafer', { color: 'brown' }),
    garment('shoes-derby', 'Black Leather Derbies', 'shoes', 'derby', { color: 'black' }),
    garment('shoes-monk', 'Burgundy Leather Monk Straps', 'shoes', 'monk', { color: 'burgundy' }),
  ];

  const photoByteCache = new Map();
  let prewarmCalls = 0;
  let boardRenderCalls = 0;
  let activeBoardRenders = 0;
  let peakBoardRenders = 0;
  let boardsSeenByCritic = 0;
  let legacyRescueCalls = 0;

  const result = await recommendFashionDeck({
    ...base,
    request: {
      sourceMode: 'catalog',
      style: 'classic',
      occasion: 'Work',
      weather: { temp: 15 },
      optionalLayer: false,
      preferences: {},
      requiredIds: [],
      budget: { amount: 3000000, currency: 'UZS' },
    },
    catalog,
    referenceBriefs: [],
    fastVisualMode: true,
    photoByteCache,
    prewarmPhotos: async (urls) => {
      prewarmCalls += 1;
      for (const u of urls) photoByteCache.set(u, Buffer.from(`img:${u}`));
    },
    boardRenderer: async (items) => {
      boardRenderCalls += 1;
      activeBoardRenders += 1;
      peakBoardRenders = Math.max(peakBoardRenders, activeBoardRenders);
      await new Promise((r) => setTimeout(r, 15));
      activeBoardRenders -= 1;
      return {
        ok: true,
        jpegBuffer: Buffer.from(`board:${items.map((x) => x.id).join('+')}`),
        width: 1024,
        height: 1024,
      };
    },
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    selectDirectorFinalists: async () => ({ status: 'timeout', tokens: [] }),
    selectCatalogCompositions: async ({ pool }) => {
      const byId = (id) => pool.find((p) => String(p.item?.id) === id)?.item;
      return {
        status: 'composed',
        looks: [
          [byId('top-sky'), byId('outer-navy'), byId('bottom-charcoal'), byId('shoes-oxford')],
          [byId('top-cream'), byId('outer-camel'), byId('bottom-sand'), byId('shoes-loafer')],
          [byId('cuff-cropped-shirt'), byId('outer-olive'), byId('bottom-navy'), byId('shoes-derby')],
        ],
        providerCalls: 1,
      };
    },
    selectCatalogRescueCompositions: async () => {
      legacyRescueCalls += 1;
      return { status: 'composed', looks: [], providerCalls: 1 };
    },
    visualCritic: async (batch, _critiqueReq, criticOpts) => {
      const attached = batch.filter((c) => Boolean(c?.editorialBoardJpeg)).length;
      if (attached > 0 || criticOpts?.editorialBoards?.size > 0) {
        boardsSeenByCritic += Math.max(attached, criticOpts?.editorialBoards?.size || 0);
      }
      return batch.map((cand) => {
        const items = cand.products || cand.items || [];
        const hasCropped = items.some((x) => String(x.id) === 'cuff-cropped-shirt');
        if (hasCropped) {
          return admittedVisualVerdict(cand, {
            referenceless: true,
            visualCohesion: 0.45,
            styleFit: 0.6,
            occasionFit: 0.7,
            formalityFit: 0.65,
            reject: true,
            weakestSlot: 'top',
            defectCategory: 'photo_quality_defect',
            repairDirective: 'Replace cropped shirt cuff zoom photo with a full clean white dress shirt',
            editorialScore: 4.9,
          });
        }
        return admittedVisualVerdict(cand, {
          referenceless: true,
          editorialScore: 8.8,
          weakestSlot: null,
        });
      });
    },
  });

  assert.equal(result.status, 'complete');
  assert.equal(result.outfits.length, 3, 'surgical 1-slot rescue lifts 2-look deck to 3/3 verified');
  assert.ok(prewarmCalls >= 1, 'prewarmPhotos populated shared photoByteCache');
  assert.ok(boardRenderCalls >= 3, '1024x1024 boards rendered for wave candidates');
  assert.ok(peakBoardRenders >= 2, `boards should render in parallel (peak=${peakBoardRenders})`);
  assert.ok(boardsSeenByCritic >= 3, 'visualCritic received pre-rendered editorialBoards');
  assert.ok(result.outfits.every((o) => o.items.every((it) => it.id !== 'cuff-cropped-shirt')),
    'cropped cuff SKU must be replaced out of final deck');
  assert.ok(result.diagnostics.modelFashionSelection?.surgicalRefinement?.approved >= 1);
  assert.equal(legacyRescueCalls, 0, 'fastVisualMode skips slow redundant legacy recomposition once 3 distinct looks are verified');
});

test('hot-path surgical editorial polish upgrades a low-scoring (<7.5) approved look in place while preserving 3/3 disjointness', async () => {
  const catalog = [
    garment('polish-top-1', 'White Poplin Dress Shirt', 'top', 'dress-shirt', { color: 'white' }),
    garment('polish-top-2', 'Sky Blue Oxford Shirt', 'top', 'shirt', { color: 'blue' }),
    garment('polish-top-3', 'Cream Merino Polo', 'top', 'polo', { color: 'cream' }),
    garment('polish-outer-1', 'Navy Wool Blazer', 'outerwear', 'blazer', { color: 'navy' }),
    garment('polish-outer-2', 'Olive Merino Cardigan', 'outerwear', 'cardigan', { color: 'olive' }),
    garment('polish-outer-3', 'Camel Wool Coat', 'outerwear', 'coat', { color: 'camel' }),
    garment('polish-bottom-1', 'Charcoal Tailored Trousers', 'bottom', 'tailored-trouser', { color: 'charcoal' }),
    garment('polish-bottom-2', 'Sand Cotton Chinos', 'bottom', 'chino', { color: 'beige' }),
    garment('polish-bottom-3', 'Navy Dress Trousers', 'bottom', 'trouser', { color: 'navy' }),
    garment('polish-shoes-1', 'Dark Brown Leather Oxfords', 'shoes', 'oxford', { color: 'brown' }),
    garment('polish-shoes-2', 'Cognac Suede Loafers', 'shoes', 'loafer', { color: 'brown' }),
    garment('polish-shoes-weak', 'Chunky Matte Grey Derbies', 'shoes', 'derby', { color: 'grey' }),
    garment('polish-shoes-polished', 'Espresso Polished Calfskin Monk Straps', 'shoes', 'monk', { color: 'brown' }),
  ];

  const result = await recommendFashionDeck({
    ...base,
    request: {
      sourceMode: 'catalog',
      style: 'classic',
      occasion: 'Work',
      weather: { temp: 16 },
      optionalLayer: false,
      preferences: {},
      requiredIds: [],
      budget: { amount: 3000000, currency: 'UZS' },
    },
    catalog,
    referenceBriefs: [],
    fastVisualMode: true,
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    selectDirectorFinalists: async () => ({ status: 'timeout', tokens: [] }),
    selectCatalogCompositions: async ({ pool }) => {
      const byId = (id) => pool.find((p) => String(p.item?.id) === id)?.item;
      return {
        status: 'composed',
        looks: [
          [byId('polish-top-1'), byId('polish-outer-1'), byId('polish-bottom-1'), byId('polish-shoes-1')],
          [byId('polish-top-2'), byId('polish-outer-2'), byId('polish-bottom-2'), byId('polish-shoes-2')],
          [byId('polish-top-3'), byId('polish-outer-3'), byId('polish-bottom-3'), byId('polish-shoes-weak')],
        ],
        providerCalls: 1,
      };
    },
    visualCritic: async (batch) => batch.map((cand) => {
      const items = cand.products || cand.items || [];
      const hasWeakShoe = items.some((x) => String(x.id) === 'polish-shoes-weak');
      if (hasWeakShoe) {
        return admittedVisualVerdict(cand, {
          referenceless: true,
          visualCohesion: 0.78,
          styleFit: 0.78,
          occasionFit: 0.82,
          formalityFit: 0.76,
          reject: false,
          editorialScore: 7.1,
          weakestSlot: 'shoes',
          defectCategory: 'footwear_mismatch',
          repairDirective: 'Replace chunky grey derbies with espresso leather monk straps or loafers',
        });
      }
      return admittedVisualVerdict(cand, {
        referenceless: true,
        editorialScore: 8.9,
        weakestSlot: null,
      });
    }),
  });

  assert.equal(result.status, 'complete');
  assert.equal(result.outfits.length, 3);
  assert.ok(result.diagnostics.modelFashionSelection?.surgicalRefinement?.polished >= 1,
    'editorial polish should upgrade the 7.1 look');
  assert.ok(result.outfits.every((o) => o.items.every((it) => it.id !== 'polish-shoes-weak')),
    'weak 7.1 shoe should be replaced by polished footwear');
  const allSkus = result.outfits.flatMap((o) => o.items.map((it) => it.id));
  assert.equal(new Set(allSkus).size, 12, 'all 3 polished looks remain 100% SKU-disjoint');
});

test('visualAtelierCompose respects photo-rights gate (skipped_unlicensed), applies when permitted, and falls back gracefully', async () => {
  const catalog = [
    garment('va-top-1', 'White Poplin Dress Shirt', 'top', 'dress-shirt', { color: 'white' }),
    garment('va-top-2', 'Sky Blue Oxford Shirt', 'top', 'shirt', { color: 'blue' }),
    garment('va-top-3', 'Cream Merino Knit Sweater', 'top', 'fine-knit', { color: 'cream' }),
    garment('va-outer-1', 'Navy Structured Wool Blazer', 'outerwear', 'blazer', { color: 'navy' }),
    garment('va-outer-2', 'Camel Single-Breasted Overcoat', 'outerwear', 'coat', { color: 'camel' }),
    garment('va-outer-3', 'Charcoal Fine Merino Cardigan', 'outerwear', 'cardigan', { color: 'charcoal' }),
    garment('va-bot-1', 'Charcoal Tailored Trousers', 'bottom', 'tailored-trouser', { color: 'charcoal' }),
    garment('va-bot-2', 'Stone Tailored Wool Trousers', 'bottom', 'tailored-trouser', { color: 'beige' }),
    garment('va-bot-3', 'Navy Pleated Dress Trousers', 'bottom', 'tailored-trouser', { color: 'navy' }),
    garment('va-shoe-1', 'Black Leather Oxfords', 'shoes', 'oxford', { color: 'black' }),
    garment('va-shoe-2', 'Dark Brown Suede Loafers', 'shoes', 'loafer', { color: 'brown' }),
    garment('va-shoe-3', 'Espresso Leather Derbies', 'shoes', 'derby', { color: 'brown' }),
  ];
  const req = {
    sourceMode: 'catalog',
    style: 'classic',
    occasion: 'Work',
    weather: { temp: 15 },
    optionalLayer: false,
    preferences: {},
    requiredIds: [],
    budget: { amount: 3000000, currency: 'UZS' },
  };
  const critic = async (batch) => batch.map((cand) => admittedVisualVerdict(cand, {
    referenceless: true,
    editorialScore: 8.8,
    weakestSlot: null,
  }));

  // 1. Default fail-closed photo-rights gate: visualAtelierCompose MUST NOT be called
  let unlicensedCalls = 0;
  const unlicensed = await recommendFashionDeck({
    ...base,
    request: req,
    catalog,
    referenceBriefs: [],
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    visualCritic: critic,
    visualAtelierAllowed: false,
    visualAtelierCompose: async () => {
      unlicensedCalls += 1;
      return { status: 'applied', outfits: [] };
    },
  });
  assert.equal(unlicensedCalls, 0, 'visualAtelierCompose must never execute when visualAtelierAllowed is false');
  assert.equal(unlicensed.diagnostics.visualAtelierStatus, 'skipped_unlicensed');

  // 2. Permitted (licensed cache or explicit local dev opt-in): runs Visual Showroom Composition,
  // rejects any hallucinated SKU, verifies authentic looks through hard gates + visual critic
  let appliedCalls = 0;
  let textComposerCalls = 0;
  const applied = await recommendFashionDeck({
    ...base,
    request: req,
    catalog,
    referenceBriefs: [],
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    visualCritic: critic,
    selectDirectorFinalists: async () => ({ status: 'timeout', tokens: [] }),
    selectCatalogCompositions: async () => {
      textComposerCalls += 1;
      return { status: 'composed', looks: [] };
    },
    visualAtelierAllowed: true,
    visualAtelierCompose: async ({ catalog: seed }) => {
      appliedCalls += 1;
      const byId = (id) => seed.find((x) => x.id === id);
      return {
        status: 'applied',
        provider: 'openrouter',
        model: 'google/gemini-2.5-flash',
        latencyMs: 510,
        outfits: [
          { directionIndex: 0, title: 'Boardroom Navy', top: byId('va-top-1'), outerwear: byId('va-outer-1'), bottom: byId('va-bot-1'), shoes: byId('va-shoe-1') },
          { directionIndex: 1, title: 'Warm Camel', top: byId('va-top-2'), outerwear: byId('va-outer-2'), bottom: byId('va-bot-2'), shoes: byId('va-shoe-2') },
          { directionIndex: 2, title: 'Refined Knit', top: byId('va-top-3'), outerwear: byId('va-outer-3'), bottom: byId('va-bot-3'), shoes: byId('va-shoe-3') },
          // Hallucinated SKU must be cleanly rejected
          { directionIndex: 3, top: { id: 'hallucinated-sku', macroCategory: 'top' }, outerwear: byId('va-outer-1'), bottom: byId('va-bot-1'), shoes: byId('va-shoe-1') },
        ],
      };
    },
  });
  assert.equal(appliedCalls, 1);
  assert.equal(textComposerCalls, 0, 'when visual atelier yields 3 verified looks, redundant text composer is skipped');
  assert.equal(applied.status, 'complete');
  assert.equal(applied.outfits.length, 3);
  assert.equal(applied.diagnostics.visualAtelierStatus, 'applied');
  assert.equal(applied.diagnostics.visualAtelier.admitted, 3);

  // 3. Fallback when visualAtelierCompose fails / returns status: 'fallback'
  const fallbackRes = await recommendFashionDeck({
    ...base,
    request: req,
    catalog,
    referenceBriefs: [],
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    visualCritic: critic,
    visualAtelierAllowed: true,
    visualAtelierCompose: async () => ({ status: 'fallback', outfits: [] }),
  });
  assert.equal(fallbackRes.status, 'complete');
  assert.equal(fallbackRes.outfits.length, 3);
  assert.equal(fallbackRes.diagnostics.visualAtelierStatus, 'fallback');

  // 4. Not configured when omitted
  const notConfigured = await recommendFashionDeck({
    ...base,
    request: req,
    catalog,
    referenceBriefs: [],
  });
  assert.equal(notConfigured.diagnostics.visualAtelierStatus, 'not_configured');
});


test('Issue #1: progressive fallback rescues recency/outerwear exhaustion and strict style/workout mismatch without regressing strict Tier 0', async () => {
  // 1. Strict Tier 0 still runs untouched when good matches exist (zero fallback flags)
  const strictRes = await recommendFashionDeck(base);
  assert.equal(strictRes.status, 'complete');
  assert.equal(strictRes.outfits.length, 3);
  assert.equal(strictRes.diagnostics.bestMatchFallback, undefined);

  // 2. Recency exclusions covering ALL outerwear + shoes in cold weather -> Tier 1 relaxes exclusions
  const allOuterAndShoes = products
    .filter((p) => p.macroCategory === 'outerwear' || p.macroCategory === 'shoes')
    .map((p) => p.id);
  const recencyRes = await recommendFashionDeck({
    ...base,
    request: {
      ...base.request,
      weather: { temp: 8, condition: 'clear' },
      budget: { amount: 1_200_000, currency: 'UZS' },
      excludedIds: allOuterAndShoes,
    },
  });
  assert.equal(recencyRes.status, 'complete');
  assert.equal(recencyRes.outfits.length, 3);
  assert.ok(recencyRes.outfits.every((look) => look.items.length === 4));

  // 3. Strict Workout occasion against classic-only inventory -> Tier 2 progressively relaxes and returns best real matches
  const workoutMismatch = await recommendFashionDeck({
    ...base,
    request: {
      sourceMode: 'catalog',
      style: 'sport',
      occasion: 'Gym workout',
      weather: { temp: 20, condition: 'clear' },
      optionalLayer: true,
    },
    referenceBriefs: [],
  });
  assert.equal(workoutMismatch.status, 'complete');
  assert.equal(workoutMismatch.outfits.length, 3);
  assert.equal(workoutMismatch.diagnostics.bestMatchFallback, true);
  assert.ok(workoutMismatch.diagnostics.fallbackTier >= 2);
  // Real catalog items only — never fabricated
  const validIds = new Set(products.map((p) => p.id));
  assert.ok(workoutMismatch.outfits.every((look) => look.items.every((it) => validIds.has(it.id))));
});


test('Issue #1 audit (#18): 0-approval visual rescue strictly ranks clean looks ahead of a higher-fashion-score photo_quality_defect look', async () => {
  let defectiveLeadId = null;
  const result = await recommendFashionDeck({
    ...base,
    request: { ...base.request, requiredIds: [], optionalLayer: true },
    referenceBriefs: [],
    visualDeckReview: true,
    canJudgeOutfit: async () => true,
    visualCritic: async (batch) => {
      defectiveLeadId = batch[0]?.id;
      return batch.map((candidate, idx) => admittedVisualVerdict(candidate, idx === 0
        ? {
            visualCohesion: 0.2,
            referenceFidelity: 0.2,
            styleFit: 0.2,
            occasionFit: 0.2,
            formalityFit: 0.2,
            defectCategory: 'photo_quality_defect',
            reject: true,
            confidence: 0.96,
          }
        : {
            visualCohesion: 0.9,
            referenceFidelity: 0.9,
            styleFit: 0.9,
            occasionFit: 0.55,
            formalityFit: 0.9,
            defectCategory: 'none',
            reject: false,
            confidence: 0.96,
          }));
    },
  });
  assert.ok(defectiveLeadId, 'expected deterministic lead candidate to be audited first');
  assert.equal(result.status, 'complete');
  assert.equal(result.outfits.length, 3);
  assert.equal(result.diagnostics.visualQualityFallback, true);
  assert.equal(result.diagnostics.visualReviewCoverage.approved, 0);
  assert.ok(
    !result.outfits.some((look) => look.id === defectiveLeadId),
    'clean non-defective looks must rank ahead of a photo_quality_defect look even when the defective look had the highest deterministic fashion.score',
  );
});
