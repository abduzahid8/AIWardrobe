jest.mock('../../store/wardrobeStore', () => ({ __esModule: true, default: { getState: jest.fn(() => ({ items: [] })) } }));
import { supabase } from '../../lib/supabase';
import { generateOutfitsFromDB } from '../../src/services/outfitGenerationService';
jest.mock('../../lib/supabase', () => ({ supabase: { auth: { onAuthStateChange: jest.fn().mockReturnValue({data:{subscription:{unsubscribe:jest.fn()}}}), getSession: jest.fn().mockResolvedValue({ data: { session: { user: { id: 'account' }, access_token: 'captured-token' } } }) }, functions: { invoke: jest.fn() }, from: jest.fn() } }));
jest.mock('../../src/services/recentOutfitIds', () => ({ getRecentShownIds: jest.fn().mockResolvedValue(['recent']), getRecentShownProductKeys: jest.fn().mockResolvedValue([]), getRecentShownLookSignatures:jest.fn().mockResolvedValue([]), recordShownOutfits: jest.fn() }));
const invoke = supabase.functions.invoke as jest.Mock;
describe('canonical stylist failure handling', () => {
  beforeEach(() => jest.clearAllMocks());
  it('returns failure without querying a local replacement when edge fails', async () => {
    invoke.mockResolvedValue({ data: null, error: new Error('unavailable') });
    expect((await generateOutfitsFromDB({ prompt: 'workout' })).success).toBe(false);
    expect(invoke).toHaveBeenCalledTimes(1);
    expect(supabase.from).not.toHaveBeenCalled();
  });
  it('rejects a successful response with an incomplete outfit', async () => {
    invoke.mockResolvedValue({ data: { success: true, outfits: [{ items: [{ id: 'shirt', name: 'Cotton shirt', macroCategory: 'top' }] }] }, error: null });
    expect((await generateOutfitsFromDB({ prompt: 'office' })).success).toBe(false);
  });
  it('sends preferences, actual weather, context and exclusions to one endpoint', async () => {
    invoke.mockResolvedValue({ data: { success: false, outfits: [] }, error: null });
    await generateOutfitsFromDB({ prompt: 'meeting', conversationContext: 'Prefer navy', weather: { temp: 0, condition: 'snow' }, preferences: { avoidColors: ['red'], maxShopBudget: {amount:250,currency:'USD'} } });
    expect(invoke).toHaveBeenCalledWith('aiw-stylist6-node-staging', expect.objectContaining({ body: expect.objectContaining({ prompt: 'meeting', conversationContext: 'Prefer navy', excludeItemIds: ['recent'], weather: { temp: 0, condition: 'snow' }, preferences: { avoidColors: ['red'], maxShopBudget: {amount:250,currency:'USD'} } }) }));
  });
});

const complete = { items: [
  { id: 'layer', name: 'Linen blazer', macroCategory: 'outerwear' },
  { id: 'shirt', name: 'Cotton shirt', macroCategory: 'top' },
  { id: 'pants', name: 'Navy trousers', macroCategory: 'bottom' },
  { id: 'shoes', name: 'Brown loafers', macroCategory: 'shoes' },
] };
it('does not accept a legacy server local fallback', async () => {
  invoke.mockResolvedValue({ data: { success: true, source: 'local', outfits: [complete] }, error: null });
  expect((await generateOutfitsFromDB({})).success).toBe(false);
});
it('keeps a valid sibling when another returned outfit is malformed', async () => {
  invoke.mockResolvedValue({ data: { success: true, source: 'ai', outfits: [null, { items: {} }, complete] }, error: null });
  const result = await generateOutfitsFromDB({});
  expect(result.success).toBe(true);
  expect(result.outfits).toHaveLength(1);
  expect(result.outfits[0].items.map(item => item.id)).toEqual(['layer', 'shirt', 'pants', 'shoes']);
});
it('keeps the server score and rejects a corrupted Stylist 5 product identity', async () => {
  invoke.mockResolvedValueOnce({data:{success:true,source:'deterministic_fallback',generationVersion:'stylist-5-editorial-v2',
    outfits:[{...complete,engineVersion:'stylist-5-editorial-v2',confidence:0.84},
      {...complete,items:[{...complete.items[0],id:''},...complete.items.slice(1)]}]},error:null});
  const result=await generateOutfitsFromDB({recordShown:false});
  expect(result.success).toBe(true);
  expect(result.outfits).toHaveLength(1);
  expect(result.outfits[0].confidence).toBe(0.84);
});
it('does not admit an over-cap server look', async () => {
  const purchased={...complete,items:complete.items.map(item=>({...item,id:`shop_${item.id}`,isShopItem:true,price:100,currency:'USD'}))};
  invoke.mockResolvedValue({data:{success:true,source:'ai',generationVersion:'stylist-5-editorial-v2',outfits:[purchased]},error:null});
  const result=await generateOutfitsFromDB({recordShown:false,preferences:{maxShopBudget:{amount:250,currency:'USD'}}});
  expect(result.success).toBe(false);
  expect(result.outfits).toEqual([]);
});
it('aborts the network request on timeout instead of leaving it running', async () => {
  jest.useFakeTimers();
  try {
    invoke.mockImplementation(() => new Promise(() => {}));
    const pending = generateOutfitsFromDB({});
    await jest.advanceTimersByTimeAsync(120_001);
    expect((await pending).error).toBe('outfit_generation_timeout');
    expect(invoke.mock.calls[invoke.mock.calls.length - 1][1].signal.aborted).toBe(true);
  } finally { jest.useRealTimers(); }
});

it('preserves authoritative item currency while mapping returned catalog prices',async()=>{
 const priced={items:complete.items.map(item=>({...item,isShopItem:true,price:800000,currency:'UZS',source_url:`https://retailer.invalid/products/${item.id}`}))};
 invoke.mockResolvedValue({data:{success:true,source:'ai',outfits:[priced]},error:null});
 const result=await generateOutfitsFromDB({weather:{temp:20,condition:'Clear'}});
 expect(result.success).toBe(true);
 expect(result.outfits[0].items.map(item=>item.currency)).toEqual(['UZS','UZS','UZS','UZS']);
 expect(result.outfits[0].items.map(item=>item.price)).toEqual([800000,800000,800000,800000]);
 expect(result.outfits[0].items.map(item=>item.shopUrl)).toEqual(complete.items.map(item=>`https://retailer.invalid/products/${item.id}`));
});

it('preserves a known budget failure for localized downstream presentation',async()=>{
 invoke.mockResolvedValue({data:null,error:{context:new Response(JSON.stringify({code:'no_outfit_within_budget'}),{status:422})}});
 const result=await generateOutfitsFromDB({});
 expect(result.success).toBe(false);expect(result.outfits).toEqual([]);expect(result.errorTranslationKey).toBe('outfitMaker.budgetTooLow');
});


describe('generation account ownership', () => {
  let listener: (event: string, session: any) => void;
  const unsubscribe = jest.fn();
  beforeEach(() => {
    jest.clearAllMocks();
    (supabase.auth.getSession as jest.Mock).mockResolvedValue({data:{session:{user:{id:'account'},access_token:'captured-token'}}});
    (supabase.auth.onAuthStateChange as jest.Mock).mockImplementation(cb => {
      listener = cb;
      return {data:{subscription:{unsubscribe}}};
    });
  });
  it('pins authorization to the requesting account', async () => {
    invoke.mockResolvedValue({data:{success:true,source:'ai',outfits:[complete]},error:null});
    expect((await generateOutfitsFromDB({})).success).toBe(true);
    expect(invoke.mock.calls[0][1].headers).toEqual({Authorization:'Bearer captured-token'});
    expect(unsubscribe).toHaveBeenCalledTimes(1);
  });
  it('rejects a result after switching accounts and does not record it', async () => {
    let finish!: (value: any) => void;
    invoke.mockImplementation(() => new Promise(resolve => {finish=resolve;}));
    const pending = generateOutfitsFromDB({});
    for(let attempts=0;!finish&&attempts<100;attempts++)await Promise.resolve();
    expect(finish).toBeDefined();
    listener?.('SIGNED_IN',{user:{id:'other'},access_token:'other-token'});
    finish({data:{success:true,source:'ai',outfits:[complete]},error:null});
    expect((await pending).success).toBe(false);
    expect(require('../../src/services/recentOutfitIds').recordShownOutfits).not.toHaveBeenCalled();
    expect(invoke.mock.calls[0][1].signal.aborted).toBe(true);
    expect(unsubscribe).toHaveBeenCalledTimes(1);
  });
  it('does not dispatch after an account switch while recency is loading', async () => {
    const recent = require('../../src/services/recentOutfitIds').getRecentShownIds;
    let finish!: (ids:string[]) => void;
    recent.mockImplementationOnce(() => new Promise((resolve:any) => {finish=resolve;}));
    const pending=generateOutfitsFromDB({});
    for(let attempts=0;!finish&&attempts<100;attempts++)await Promise.resolve();
    expect(finish).toBeDefined();
    listener?.('SIGNED_OUT',null);
    finish(['private-old-account-id']);
    expect((await pending).success).toBe(false);
    expect(invoke).not.toHaveBeenCalled();
  });
  it('rejects missing authentication without calling the provider', async () => {
    (supabase.auth.getSession as jest.Mock).mockResolvedValueOnce({data:{session:null}});
    expect((await generateOutfitsFromDB({})).success).toBe(false);
    expect(invoke).not.toHaveBeenCalled();
  });
  it.each(['session', 'recency'])('bounds stalled %s loading before provider dispatch', async stage => {
    jest.useFakeTimers();
    try {
      if (stage === 'session') (supabase.auth.getSession as jest.Mock).mockImplementationOnce(() => new Promise(() => {}));
      else require('../../src/services/recentOutfitIds').getRecentShownIds.mockImplementationOnce(() => new Promise(() => {}));
      const pending = generateOutfitsFromDB({});
      await jest.advanceTimersByTimeAsync(120_001);
      expect((await pending).error).toBe('outfit_generation_timeout');
      expect(invoke).not.toHaveBeenCalled();
      expect(jest.getTimerCount()).toBe(0);
    } finally { jest.useRealTimers(); }
  });
  it('permits same-account token refresh without changing the captured credential', async () => {
    let finish!: (value:any) => void;
    invoke.mockImplementation(() => new Promise(resolve => {finish=resolve;}));
    const pending=generateOutfitsFromDB({});
    for(let attempts=0;!finish&&attempts<100;attempts++)await Promise.resolve();
    expect(finish).toBeDefined();
    listener('TOKEN_REFRESHED',{user:{id:'account'},access_token:'refreshed-token'});
    finish({data:{success:true,source:'ai',outfits:[complete]},error:null});
    expect((await pending).success).toBe(true);
    expect(invoke.mock.calls[0][1].headers.Authorization).toBe('Bearer captured-token');
  });

  it('rejects an account change between the initial read and listener registration', async () => {
    (supabase.auth.getSession as jest.Mock)
      .mockResolvedValueOnce({data:{session:{user:{id:'account'},access_token:'captured-token'}}})
      .mockResolvedValueOnce({data:{session:{user:{id:'other'},access_token:'other-token'}}});
    expect((await generateOutfitsFromDB({})).error).toBe('generation_account_changed');
    expect(invoke).not.toHaveBeenCalled();
    expect(unsubscribe).toHaveBeenCalledTimes(1);
  });

});

describe('client request admission',()=>{
 beforeEach(()=>{
  jest.clearAllMocks();
  (supabase.auth.getSession as jest.Mock).mockResolvedValue({data:{session:{user:{id:'account'},access_token:'captured-token'}}});
  (supabase.auth.onAuthStateChange as jest.Mock).mockReturnValue({data:{subscription:{unsubscribe:jest.fn()}}});
  require('../../src/services/recentOutfitIds').getRecentShownIds.mockResolvedValue(['recent']);
  invoke.mockResolvedValue({data:{success:false,outfits:[]},error:null});
 });
 it.each([{limit:16},{prompt:'x'.repeat(1001)},{selectedItemIds:Array(201).fill('item')}])('invalid client request does not call the metered endpoint: %j',async params=>{
  const result=await generateOutfitsFromDB(params);
  expect(result.success).toBe(false);expect(result.errorTranslationKey).toBe('outfitMaker.invalidRequest');expect(invoke).not.toHaveBeenCalled();
 });
 it('retains the complete supported prompt and selected pool at the boundary',async()=>{
  const params={prompt:'x'.repeat(1000),selectedItemIds:Array.from({length:200},(_,i)=>'item-'+i),limit:15};
  await generateOutfitsFromDB(params);
  expect(invoke).toHaveBeenCalledTimes(1);expect(invoke.mock.calls[0][1].body).toEqual(expect.objectContaining(params));
 });
});

it('surfaces a stable failure for a starved shop-only Home deck without relaxing history', async () => {
  // The server is authoritative for recency fallback (rotation-pruned expansion
  // and partial decks). A second client invoke would duplicate metered work and
  // discard the planner's rotation decision, so the client sends history once
  // and reports the server code honestly.
  invoke.mockReset();
  require('../../src/services/recentOutfitIds').getRecentShownProductKeys.mockResolvedValueOnce(['id:shoe']);
  invoke.mockResolvedValueOnce({ data: null, error: { context: new Response(JSON.stringify({code:'no_matching_clothing'}), {status:422}) } });
  const params = {stylePreferences:'business_casual', occasion:'Team Collaboration', allowRecentFallback:true, weather:{temp:20, condition:'clear'}, preferences:{avoidColors:['red']}};
  const result = await generateOutfitsFromDB(params);
  expect(result.success).toBe(false);
  expect(result.code).toBe('no_matching_clothing');
  expect(result.errorTranslationKey).toBe('outfitMaker.noMatchingClothing');
  expect(invoke).toHaveBeenCalledTimes(1);
  const sent = invoke.mock.calls[0][1].body;
  expect(sent.excludeItemIds).toEqual(['recent']);
  expect(sent.excludeProductKeys).toEqual(['id:shoe']);
  expect(sent.preferences).toEqual(params.preferences);
});

it('does not relax history for other failure categories or ordinary requests', async () => {
  invoke.mockReset();
  invoke.mockResolvedValue({data:null, error:{context:new Response(JSON.stringify({code:'no_outfit_within_budget'}),{status:422})}});
  await generateOutfitsFromDB({stylePreferences:'business_casual', occasion:'Team Collaboration', allowRecentFallback:true});
  expect(invoke).toHaveBeenCalledTimes(1);
});


it('does not retry when only product identity history exhausts a shop slot', async () => {
  invoke.mockReset();
  const history = require('../../src/services/recentOutfitIds');
  history.getRecentShownIds.mockResolvedValueOnce([]);
  history.getRecentShownProductKeys.mockResolvedValueOnce(['id:shoe']);
  invoke.mockResolvedValueOnce({data:null,error:{context:new Response(JSON.stringify({code:'no_matching_clothing'}),{status:422})}});
  const result = await generateOutfitsFromDB({stylePreferences:'business_casual',occasion:'Team Collaboration',allowRecentFallback:true});
  expect(result.success).toBe(false);
  expect(invoke).toHaveBeenCalledTimes(1);
  expect(invoke.mock.calls[0][1].body.excludeProductKeys).toEqual(['id:shoe']);
});


it('keeps an exhausted footwear pool failure on the same Home occasion constraints', async () => {
  invoke.mockReset();
  const history = require('../../src/services/recentOutfitIds');
  history.getRecentShownIds.mockResolvedValueOnce(['recent']);
  history.getRecentShownProductKeys.mockResolvedValueOnce(['id:shoe']);
  invoke.mockResolvedValueOnce({data:null,error:{context:new Response(JSON.stringify({code:'no_matching_clothing'}),{status:422})}});
  const result = await generateOutfitsFromDB({stylePreferences:'old_money',occasion:'Night-Time Dinner',allowRecentFallback:true});
  expect(result.success).toBe(false);
  expect(invoke).toHaveBeenCalledTimes(1);
  const [sent] = invoke.mock.calls.map((call: any[]) => call[1].body);
  expect(sent.stylePreferences).toBe('old_money');
  expect(sent.excludeItemIds).toEqual(['recent']);
  expect(sent.excludeProductKeys).toEqual(['id:shoe']);
});

it('requests a catalog-only pool for the shop-only Home deck', async () => {
  invoke.mockReset();
  invoke.mockResolvedValue({data:{success:false,outfits:[]},error:null});
  await generateOutfitsFromDB({stylePreferences:'business_casual',occasion:'Team Collaboration',allowRecentFallback:true});
  expect(invoke.mock.calls[0][1].body.catalogOnly).toBe(true);
});

it('preserves server-approved Stylist 6 three-piece and cross-currency decks across generateOutfitsFromDB and validatedDailyOutfits', async () => {
  const { validatedDailyOutfits } = require('../../src/services/dailyOutfitCache');
  const { parseCbuBudgetRates } = require('../../src/domain/budgetFx');
  const now = Date.now();
  const uzToday = new Date(now + 5 * 3600_000);
  const dd = String(uzToday.getUTCDate()).padStart(2, '0');
  const mm = String(uzToday.getUTCMonth() + 1).padStart(2, '0');
  const yyyy = uzToday.getUTCFullYear();
  const snapshot = parseCbuBudgetRates([
    { Ccy: 'USD', Nominal: '1', Rate: '12800', Date: `${dd}.${mm}.${yyyy}` },
    { Ccy: 'EUR', Nominal: '1', Rate: '13800', Date: `${dd}.${mm}.${yyyy}` },
    { Ccy: 'GBP', Nominal: '1', Rate: '16200', Date: `${dd}.${mm}.${yyyy}` },
  ], now);
  const s6Outfit = {
    id: 's6_look_1',
    description: 'Fine merino knit over tailored trousers with suede loafers.',
    confidence: 0.91,
    selectionSource: 'ai',
    direction: { id: 'signature', qualified: true },
    fashionDiagnostics: { visualVerdict: 'JUDGED', personalization: { adjustment: 0.04 } },
    offerVerification: { directProductUrlCount: 3, searchFallbackCount: 0 },
    items: [
      { id: 'top_1', name: 'Fine merino knit polo', macroCategory: 'top', isShopItem: true, price: 60, currency: 'USD', shopUrl: 'https://retailer.invalid/products/top-1', priceFreshness: 'fresh', priceAgeDays: 2 },
      { id: 'shop_bot_1', name: 'Tailored wool trousers', macroCategory: 'bottom', isShopItem: true, price: 70, currency: 'USD', shopUrl: 'https://retailer.invalid/products/bot-1', priceFreshness: 'fresh', priceAgeDays: 2 },
      { id: 'shop_sho_1', name: 'Brown suede loafers', macroCategory: 'shoes', isShopItem: true, price: 80, currency: 'USD', shopUrl: 'https://retailer.invalid/products/sho-1', priceFreshness: 'fresh', priceAgeDays: 2 },
    ],
  };
  invoke.mockReset();
  invoke.mockResolvedValueOnce({
    data: {
      success: true,
      status: 'complete',
      source: 'stylist-6-cloud',
      generationVersion: 'stylist-6-cloud-staging-1',
      generationRequestId: 'req-s6-home-1',
      compositionProtocol: 'optional-layer-v1',
      visualStatus: 'NVIDIA_APPLIED',
      currencyConversion: {
        active: true,
        source: 'CBU',
        asOf: snapshot.asOf,
        snapshotId: snapshot.id,
        budgetCurrency: 'UZS',
        snapshot,
      },
      outfits: [s6Outfit],
    },
    error: null,
  });
  const result = await generateOutfitsFromDB({
    stylePreferences: 'old_money',
    occasion: 'Date',
    anchorItemId: 'shop_top_1',
    weather: { temp: 22, condition: 'clear' },
    preferences: { maxShopBudget: { amount: 3_000_000, currency: 'UZS' } },
    recordShown: false,
  });
  expect(result.success).toBe(true);
  expect(result.compositionProtocol).toBe('optional-layer-v1');
  expect(result.outfits).toHaveLength(1);
  expect(result.outfits[0].engineVersion).toBe('stylist-6-cloud-staging-1');
  expect(result.outfits[0].selectionSource).toBe('ai');
  expect(result.outfits[0].confidence).toBe(0.91);
  expect(result.outfits[0].direction?.id).toBe('signature');
  expect(result.outfits[0].items).toHaveLength(3);
  expect(result.outfits[0].items[0].priceFreshness).toBe('fresh');

  // Unverified partial Stylist 6 response is rejected fail-closed
  invoke.mockResolvedValueOnce({
    data: {
      success: true,
      status: 'partial',
      source: 'stylist-6-cloud',
      generationVersion: 'stylist-6-cloud-staging-1',
      visualStatus: 'NVIDIA_ABSTAINED',
      outfits: [s6Outfit],
    },
    error: null,
  });
  const unverifiedPartial = await generateOutfitsFromDB({
    stylePreferences: 'old_money',
    occasion: 'Date',
    recordShown: false,
  });
  expect(unverifiedPartial.success).toBe(false);
  expect(unverifiedPartial.code).toBe('stylist6_incomplete_cloud_deck');

  // Home daily cache accepts the 3-piece Stylist 6 look in mild weather and invalidates it if weather turns freezing
  const validMild = validatedDailyOutfits(result.outfits, 'old_money', 'Date', { temp: 22, condition: 'clear' });
  expect(validMild).toHaveLength(1);
  const validFreezing = validatedDailyOutfits(result.outfits, 'old_money', 'Date', { temp: -5, condition: 'snow' });
  expect(validFreezing).toHaveLength(0);
});

it('accepts Stylist 6 best_match_partial dress and sparse-wardrobe fallback looks across generateOutfitsFromDB and daily cache', async () => {
  const { validatedDailyOutfits } = require('../../src/services/dailyOutfitCache');
  invoke.mockReset();
  invoke.mockResolvedValueOnce({
    data: {
      success: true,
      status: 'partial',
      source: 'stylist-6-cloud-staging',
      generationVersion: 'stylist-6-cloud-staging-1',
      generationRequestId: 'req-s6-best-match-1',
      compositionProtocol: 'optional-layer-v1',
      visualStatus: 'NOT_RUN',
      diagnostics: { bestMatchFallback: true, sparseWardrobePartialSlots: true },
      visualReceipt: { displayedJudged: 0, displayedLooks: 1, visualApproval: 'best_match_fallback' },
      outfits: [{
        id: 'outfit_1',
        description: 'Best available dress pairing from your wardrobe.',
        confidence: 0.72,
        selectionSource: 'deterministic_fallback',
        items: [
          { id: 'dress_1', name: 'Black midi dress', macroCategory: 'dress', isShopItem: false },
          { id: 'shoes_1', name: 'White leather sneakers', macroCategory: 'shoes', isShopItem: false },
        ],
      }],
    },
    error: null,
  });
  const result = await generateOutfitsFromDB({
    stylePreferences: 'classic',
    occasion: 'Dinner',
    sourceMode: 'wardrobe',
    weather: { temp: 2, condition: 'cold' },
    recordShown: false,
  });
  expect(result.success).toBe(true);
  expect(result.source).toBe('deterministic_fallback');
  expect(result.outfits).toHaveLength(1);
  expect(result.outfits[0].fashionDiagnostics?.bestMatchFallback).toBe(true);
  expect(result.outfits[0].fashionDiagnostics?.sparseWardrobePartialSlots).toBe(true);
  // Best-match fallback looks remain valid in daily cache even when weather is tight.
  expect(validatedDailyOutfits(result.outfits, 'classic', 'Dinner', { temp: 2, condition: 'cold' })).toHaveLength(1);
  // Sparse-wardrobe partial slots are rejected on non-wardrobe/shop items.
  const shopSparse = [{
    ...result.outfits[0],
    items: [{ id: 'shop_top_1', name: 'White shirt', macroCategory: 'top', isShopItem: true }],
  }];
  expect(validatedDailyOutfits(shopSparse, 'classic', 'Dinner', { temp: 20, condition: 'clear' })).toHaveLength(0);
});
