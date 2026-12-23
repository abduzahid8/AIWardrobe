/** @jest-environment node */
import { OutfitGenerationFailure } from '../../src/services/outfitGenerationFailure';

function loadDevModule(): typeof import('../../src/services/stylist6Dev') {
  let mod: typeof import('../../src/services/stylist6Dev') | undefined;
  jest.isolateModules(() => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    mod = require('../../src/services/stylist6Dev') as typeof import('../../src/services/stylist6Dev');
  });
  if (!mod) throw new Error('module failed to load');
  return mod;
}

const previousDev = (globalThis as any).__DEV__;
const previousFlag = process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE;
const previousBeta = process.env.EXPO_PUBLIC_STYLIST6_BETA;
const previousStage = process.env.EXPO_PUBLIC_APP_STAGE;
const previousRenderCanary = process.env.EXPO_PUBLIC_STYLIST6_RENDER_CANARY;
const previousLocalDefault = process.env.EXPO_PUBLIC_STYLIST6_LOCAL_DEFAULT;
afterEach(() => {
  (globalThis as any).__DEV__ = previousDev;
  if (previousFlag === undefined) delete process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE;
  else process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = previousFlag;
  if (previousBeta === undefined) delete process.env.EXPO_PUBLIC_STYLIST6_BETA;
  else process.env.EXPO_PUBLIC_STYLIST6_BETA = previousBeta;
  if (previousStage === undefined) delete process.env.EXPO_PUBLIC_APP_STAGE;
  else process.env.EXPO_PUBLIC_APP_STAGE = previousStage;
  if (previousRenderCanary === undefined) delete process.env.EXPO_PUBLIC_STYLIST6_RENDER_CANARY;
  else process.env.EXPO_PUBLIC_STYLIST6_RENDER_CANARY = previousRenderCanary;
  if (previousLocalDefault === undefined) delete process.env.EXPO_PUBLIC_STYLIST6_LOCAL_DEFAULT;
  else process.env.EXPO_PUBLIC_STYLIST6_LOCAL_DEFAULT = previousLocalDefault;
  jest.restoreAllMocks();
});

describe('stylist6 cloud completion safety', () => {
  test('three server-owned looks retain their existing complete contract', () => {
    const { stylist6CloudCompletion } = loadDevModule();
    expect(stylist6CloudCompletion({
      success: true, generationVersion: 'stylist-6-cloud-staging-1',
      status: 'complete', outfits: [{}, {}, {}],
    })).toBe('complete');
  });
  test('one or two model-approved displayed looks may render honestly, never three invented looks', () => {
    const { stylist6CloudCompletion } = loadDevModule();
    const partial = {
      success: true, generationVersion: 'stylist-6-cloud-staging-1',
      status: 'partial', visualStatus: 'NVIDIA_APPLIED',
      outfits: [{ id: 'look1', fashionDiagnostics: { visualVerdict: 'JUDGED' } },
        { id: 'look2', fashionDiagnostics: { visualVerdict: 'JUDGED' } }],
      visualReceipt: { displayedJudged: 2, displayedLooks: 2, visualApproval: 'verified_partial' },
    };
    expect(stylist6CloudCompletion(partial)).toBe('verified_partial');
    expect(stylist6CloudCompletion({ ...partial, visualReceipt: {
      displayedJudged: 1, displayedLooks: 2, visualApproval: 'verified_partial',
    } })).toBeNull();
    expect(stylist6CloudCompletion({ ...partial, outfits: [{ id: 'unreviewed' },
      partial.outfits[1]] })).toBeNull();
    expect(stylist6CloudCompletion({ ...partial, visualReceipt: {
      displayedJudged: 2, displayedLooks: 2, visualApproval: 'unverified_fallback',
    } })).toBeNull();
    expect(stylist6CloudCompletion({ ...partial, visualStatus: 'NVIDIA_ABSTAINED' })).toBeNull();
    expect(stylist6CloudCompletion({ ...partial, outfits: [{}, {}, {}],
      visualReceipt: { displayedJudged: 3, displayedLooks: 3 } })).toBeNull();
  });
  test('wrong engine, unsuccessful response and missing receipt cannot masquerade as cloud results', () => {
    const { stylist6CloudCompletion } = loadDevModule();
    expect(stylist6CloudCompletion({ success: true, generationVersion: 'stylist-5-v2',
      status: 'complete', outfits: [{}, {}, {}] })).toBeNull();
    expect(stylist6CloudCompletion({ success: false, generationVersion: 'stylist-6-cloud-staging-1',
      status: 'complete', outfits: [{}, {}, {}] })).toBeNull();
    expect(stylist6CloudCompletion({ success: true, generationVersion: 'stylist-6-cloud-staging-1',
      status: 'partial', visualStatus: 'NVIDIA_APPLIED', outfits: [{}] })).toBeNull();
  });
});

describe('Stylist 6 cloud default and release boundary', () => {
  test('Stylist 6 Cloud is active by default across dev and production while loopback dev bridge stays closed in release', () => {
    (globalThis as any).__DEV__ = false;
    delete process.env.EXPO_PUBLIC_STYLIST6_BETA;
    delete process.env.EXPO_PUBLIC_APP_STAGE;
    const prod = loadDevModule();
    expect(prod.STYLIST6_CLOUD_ENABLED).toBe(true);
    expect(prod.STYLIST6_DEV_ENABLED).toBe(false);

    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const prodWithBridgeFlag = loadDevModule();
    expect(prodWithBridgeFlag.STYLIST6_CLOUD_ENABLED).toBe(true);
    expect(prodWithBridgeFlag.STYLIST6_DEV_ENABLED).toBe(false);
  });

  test('Stylist 6 Cloud stays enabled even when EXPO_PUBLIC_STYLIST6_BETA=false (Stylist 5 removed)', () => {
    (globalThis as any).__DEV__ = false;
    delete process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE;
    process.env.EXPO_PUBLIC_STYLIST6_BETA = 'false';
    expect(loadDevModule().STYLIST6_CLOUD_ENABLED).toBe(true);
    process.env.EXPO_PUBLIC_STYLIST6_BETA = 'true';
    expect(loadDevModule().STYLIST6_CLOUD_ENABLED).toBe(true);
  });
});

describe('stylist6 dev bridge client', () => {
  test('gate is off without the explicit dev opt-in, even in dev bundles', () => {
    (globalThis as any).__DEV__ = true;
    delete process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE;
    expect(loadDevModule().STYLIST6_DEV_ENABLED).toBe(false);
  });

  test('gate is off in release builds even with the flag set', () => {
    (globalThis as any).__DEV__ = false;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    expect(loadDevModule().STYLIST6_DEV_ENABLED).toBe(false);
  });

  test('gate opens only for dev bundles with the explicit opt-in', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    expect(loadDevModule().STYLIST6_DEV_ENABLED).toBe(true);
  });

  test('only stylist-6-dev versions count as Stylist 6 decks', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { isStylist6DevVersion } = loadDevModule();
    expect(isStylist6DevVersion('stylist-6-dev-local-20261111')).toBe(true);
    expect(isStylist6DevVersion('stylist-5-editorial-v2-rc-20261109-r2')).toBe(false);
    expect(isStylist6DevVersion(undefined)).toBe(false);
    expect(isStylist6DevVersion('')).toBe(false);
  });

  test('request body preserves SKU identity, prices, photos and engine inputs', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { buildStylist6BridgeBody } = loadDevModule();
    const row = {
      id: 'shop_123', name: 'Wool Blazer', brand: 'Burton', price: 79, currency: 'GBP',
      image_url: 'https://example.com/blazer.jpg', source_url: 'https://example.com/buy',
      description: 'blazer', is_active: true,
    };
    const body = buildStylist6BridgeBody({
      request: { style: 'classic', occasion: 'Work', brief: 'Work', weather: { temp: 20, condition: 'clear' } },
      catalogRows: [row],
    });
    expect(body.catalogRows).toEqual([row]);
    expect(body.request.style).toBe('classic');
    expect(body.request.occasion).toBe('Work');

    const enriched = buildStylist6BridgeBody({
      request: {
        style: 'classic',
        occasion: 'Work',
        brief: 'Work',
        requiredIds: [' w-1 ', 'w-1', '', 'w-2'],
        sourceMode: 'hybrid',
        language: 'ru-RU' as any,
      },
      catalogRows: [row],
      wardrobeItems: [{ id: 'w-1', name: 'Owned shirt', macroCategory: 'top', imageUrl: 'https://example.com/w1.jpg' }],
    });
    expect(enriched.request.requiredIds).toEqual(['w-1', 'w-2']);
    expect(enriched.request.sourceMode).toBe('mixed');
    expect(enriched.request.language).toBe('ru');
    expect(enriched.wardrobeItems).toHaveLength(1);
    expect(enriched.wardrobeItems?.[0]).toMatchObject({ id: 'w-1', isWardrobe: true, isShopItem: false });
  });

  test('disabled gate throws without touching the network', async () => {
    (globalThis as any).__DEV__ = false;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Bridge } = loadDevModule();
    const fetchSpy = jest.spyOn(globalThis, 'fetch' as any);
    await expect(invokeStylist6Bridge({
      request: { style: 'classic', occasion: 'Work', brief: '' },
      catalogRows: [{ id: 'x' }],
    })).rejects.toMatchObject({ code: 'stylist6_dev_disabled' });
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  test('a Stylist 6 ranking failure surfaces its real code, never a Stylist 5 label', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Bridge } = loadDevModule();
    jest.spyOn(globalThis, 'fetch' as any).mockResolvedValue({
      ok: false,
      status: 502,
      json: async () => ({ success: false, code: 'stylist6_no_feasible_looks', stage: 'stylist6_ranking' }),
    } as any);
    const failure: any = await invokeStylist6Bridge({
      request: { style: 'classic', occasion: 'Work', brief: '' },
      catalogRows: [{ id: 'x' }],
    }).catch((error) => error);
    // Identity check by contract, not instanceof: the module under test is
    // loaded in an isolated registry with its own class copy.
    expect(failure?.name).toBe('OutfitGenerationFailure');
    expect(failure?.code).toBe('stylist6_no_feasible_looks');
    expect(String(failure?.code)).not.toMatch(/stylist-?5/i);
  });

  test('exact-deck acceptance keeps knit-top Stylist 6 looks with identity intact', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { acceptStylist6DevDeck } = loadDevModule();
    const knitTop = {
      id: 'top-knit-1', macroCategory: 'top', color: 'cream', name: 'Milk-colored extra-fine merino wool crew neck',
      brand: 'B', imageUrl: 'https://example.com/knit.jpg', image: 'https://example.com/knit.jpg',
      isShopItem: true, price: 120, currency: 'USD', shopUrl: 'https://example.com/buy-knit',
    };
    const look = {
      id: 's6_1', description: 'Stylist 6 look',
      items: [
        knitTop,
        { id: 'outer-1', macroCategory: 'outerwear', name: 'Wool Overcoat', imageUrl: 'https://example.com/o.jpg', isShopItem: true, price: 300, currency: 'USD' },
        { id: 'bottom-1', macroCategory: 'bottom', name: 'Wool pants', imageUrl: 'https://example.com/b.jpg', isShopItem: true, price: 150, currency: 'USD' },
        { id: 'shoes-1', macroCategory: 'shoes', name: 'Loafer', imageUrl: 'https://example.com/s.jpg', isShopItem: true, price: 200, currency: 'USD' },
      ],
    };
    const { accepted, rejections } = acceptStylist6DevDeck([look]);
    expect(accepted).toHaveLength(1);
    expect(accepted[0].items[0]).toMatchObject({ id: 'top-knit-1', price: 120, currency: 'USD' });
    expect(rejections).toEqual({});
  });

  test('exact-deck acceptance counts unrenderable looks without repairing them', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { acceptStylist6DevDeck } = loadDevModule();
    const item = (id: string, macroCategory: string, extra: Record<string, unknown> = {}) => ({
      id, macroCategory, name: `${macroCategory} ${id}`, imageUrl: 'https://example.com/x.jpg', isShopItem: true, ...extra,
    });
    const deck = (items: Record<string, unknown>[]) => ({ id: `look-${Math.random()}`, items });
    const { accepted, rejections } = acceptStylist6DevDeck([
      // Duplicate ids with otherwise valid slots.
      deck([item('same', 'top'), item('same', 'outerwear'), item('b', 'bottom'), item('s', 'shoes')]),
      // One cleartext photo with otherwise valid slots.
      deck([{ ...item('t', 'top'), imageUrl: 'http://plain.example.com/a.jpg', image: undefined }, item('o', 'outerwear'), item('b', 'bottom'), item('s', 'shoes')]),
      // Wrong slot multiplicity.
      deck([item('a', 'top'), item('b', 'top'), item('c', 'bottom')]),
      // Owned piece in a shop-pipeline deck.
      deck([{ ...item('t', 'top'), isShopItem: false }, item('o', 'outerwear'), item('b', 'bottom'), item('s', 'shoes')]),
      'not-a-look',
    ]);
    expect(accepted).toHaveLength(0);
    expect(rejections).toMatchObject({
      invalid_product_identity: 1, unrenderable_photo: 1, structure: 2, source_or_anchor: 1,
    });

    // Source-aware acceptance allows owned garments in wardrobe/mixed local bridge decks.
    const ownedItem = (id: string, macroCategory: string) => item(id, macroCategory, { isShopItem: false, isWardrobe: true });
    expect(acceptStylist6DevDeck([
      deck([ownedItem('wt', 'top'), ownedItem('wb', 'bottom'), ownedItem('ws', 'shoes')]),
    ], 'wardrobe').accepted).toHaveLength(1);
    expect(acceptStylist6DevDeck([
      deck([ownedItem('wt', 'top'), item('so', 'outerwear'), item('sb', 'bottom'), item('ss', 'shoes')]),
    ], 'mixed').accepted).toHaveLength(1);
  });

  test('a Stylist 6 deck resolves with its own engine version', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Bridge, isStylist6DevVersion } = loadDevModule();
    const deck = {
      success: true,
      generationVersion: 'stylist-6-dev-local-20261111',
      source: 'stylist-6-dev-local',
      outfits: [
        {
          id: 's6_1', description: 'Stylist 6 look', concept: { id: 'c', title: 'Concept' },
          stylingTips: [], confidence: 0.8, matchScore: 0.8, engineVersion: 'stylist-6-dev-local-20261111',
          items: [{
            id: 'shop_1', macroCategory: 'top', color: 'navy', name: 'Shirt', brand: 'B',
            imageUrl: 'https://example.com/s.jpg', image: 'https://example.com/s.jpg',
            isShopItem: true, price: 50, currency: 'USD', shopUrl: 'https://example.com/buy',
          }],
        },
      ],
    };
    jest.spyOn(globalThis, 'fetch' as any).mockResolvedValue({
      ok: true, status: 200, json: async () => deck,
    } as any);
    const data = await invokeStylist6Bridge({
      request: { style: 'classic', occasion: 'Work', brief: '' },
      catalogRows: [{ id: 'shop_1' }],
    });
    expect(isStylist6DevVersion(data.generationVersion)).toBe(true);
    expect(data.outfits).toHaveLength(1);
    expect(data.outfits[0].items[0]).toMatchObject({ id: 'shop_1', price: 50, currency: 'USD' });
  });
});

describe('safe visual receipt reporting for owner iOS screenshots',()=>{
  test('NVIDIA_ABSTAINED exposes bounded cause and counts without leaking provider data',()=>{
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const {stylist6VisualDiagnostic}=loadDevModule();
    const received={
      visualStatus:'NVIDIA_ABSTAINED',
      visualReceipt:{
        providerCalls:0,validVerdicts:0,abstentions:4,
        events:[{
          reason:'reference_unresolved',outcome:'abstain',
          candidateId:'PRIVATE-SKU', imageUrl:'https://seller.example/private.jpg',
          jwt:'PRIVATE-JWT',apiKey:'PRIVATE-KEY',
        }],
      },
    };
    expect(stylist6VisualDiagnostic(received)).toBe('NVIDIA_ABSTAINED c0/v0/a4 · reference_unresolved');
  });

  test('partial NVIDIA_APPLIED names how many displayed looks actually have evidence',()=>{
    (globalThis as any).__DEV__=true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE='true';
    const {stylist6VisualDiagnostic}=loadDevModule();
    const response={
      visualStatus:'NVIDIA_APPLIED',
      visualReceipt:{
        providerCalls:3, validVerdicts:2, abstentions:2,
        displayedLooks:3, displayedJudged:1,
        events:[{reason:'product_image_unresolved',mediaSlot:'outerwear',
          mediaFailure:'http_403',source:'Bearer PRIVATE_TOKEN',url:'https://private.example'}],
      },
    };
    expect(stylist6VisualDiagnostic(response)).toBe(
      'NVIDIA_APPLIED c3/v2/a2 · shown1/3 · product_image_unresolved (outerwear/http_403)');
  });

  test('unknown server strings are never echoed or treated as a verdict',()=>{
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const {stylist6VisualDiagnostic}=loadDevModule();
    expect(stylist6VisualDiagnostic({visualStatus:'NVIDIA_ABSTAINED',visualReceipt:{
      events:[{reason:'Bearer secret-key'}],providerCalls:-100,validVerdicts:0,abstentions:20,
    }})).toBe('NVIDIA_ABSTAINED');
    expect(stylist6VisualDiagnostic({visualStatus:'arbitrary_server_echo'})).toBeNull();
    expect(stylist6VisualDiagnostic({visualStatus:'NVIDIA_NOT_RUN'})).toBe('NVIDIA_NOT_RUN');
  });
});

describe('stylist6 cloud staging client', () => {
  const mockInvoke = jest.fn();
  const mockFrom = jest.fn();
  beforeEach(() => {
    mockInvoke.mockReset();
    mockFrom.mockReset();
    // The cloud client resolves supabase lazily; mock the whole module so no
    // network or real client is involved.
    jest.mock('../../lib/supabase', () => ({
      supabase: {
        auth: { getSession: async () => ({ data: { session: { access_token: 'test-token' } } }) },
        functions: { invoke: mockInvoke },
        from: mockFrom,
      },
    }));
  });

  const recoverablePhotoDeck=(id='qa-native-paid-request-0001')=>{
    const roles=['top','outerwear','bottom','shoes'];
    const outfit=(n:number)=>({
      id:'complete-look-'+n,
      items:roles.map(role=>({
        id:'actual-source-'+role+'-'+n,macroCategory:role,
        isShopItem:true,imageUrl:'https://example.com/source-'+role+n+'.jpg',
        shopUrl:'https://example.com/merchant/'+role+n,
        price:1000,currency:'UZS',
      })),
      fashionDiagnostics:{visualVerdict:'JUDGED'},
    });
    return {
      generationRequestId:id,success:true,generationVersion:'stylist-6-cloud-staging-1',
      status:'partial',sourceMode:'catalog',visualStatus:'NVIDIA_APPLIED',
      visualReceipt:{visualApproval:'verified_partial',displayedJudged:2,
        displayedLooks:2},
      outfits:[outfit(1),outfit(2)],
    };
  };
  test('a paid complete photo-approved response is restored READ-ONLY without a second generation',async()=>{
    (globalThis as any).__DEV__=true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE='true';
    const mod=loadDevModule();
    const id='qa-native-paid-request-0001';
    const accepted=recoverablePhotoDeck(id);
    const query={
      select:jest.fn(),eq:jest.fn(),abortSignal:jest.fn(),maybeSingle:jest.fn(),
    };
    query.select.mockReturnValue(query);
    query.eq.mockReturnValue(query);
    query.abortSignal.mockReturnValue(query);
    query.maybeSingle.mockResolvedValue({data:{response_payload:accepted},error:null});
    mockFrom.mockReturnValue(query);
    const controller=new AbortController();
    expect(await mod.recoverStylist6CloudResult(id,{signal:controller.signal}))
      .toEqual(accepted);
    expect(mockFrom).toHaveBeenCalledTimes(1);
    expect(mockFrom).toHaveBeenCalledWith('stylist6_completed_results');
    expect(query.eq).toHaveBeenCalledWith('request_id',id);
    expect(query.abortSignal).toHaveBeenCalledWith(controller.signal);
    expect(mockInvoke).not.toHaveBeenCalled();
  });
  test('unauthorized/missing/wrong-identity or unphotographed result fails CLOSED',async()=>{
    (globalThis as any).__DEV__=true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE='true';
    const mod=loadDevModule();
    const query={
      select:jest.fn().mockReturnThis(),
      eq:jest.fn().mockReturnThis(),
      maybeSingle:jest.fn(),
    };
    mockFrom.mockReturnValue(query);
    query.maybeSingle.mockResolvedValueOnce({data:null,error:null});
    expect(await mod.recoverStylist6CloudResult('qa-native-paid-request-0001')).toBeNull();
    query.maybeSingle.mockResolvedValueOnce({
      data:{response_payload:recoverablePhotoDeck('some-other-user-request')},
      error:null,
    });
    expect(await mod.recoverStylist6CloudResult('qa-native-paid-request-0001')).toBeNull();
    query.maybeSingle.mockResolvedValueOnce({
      data:{response_payload:{...recoverablePhotoDeck(),
        visualReceipt:{displayedJudged:1,displayedLooks:2,
          visualApproval:'verified_partial'}}},
      error:null,
    });
    expect(await mod.recoverStylist6CloudResult('qa-native-paid-request-0001')).toBeNull();
    query.maybeSingle.mockResolvedValueOnce({
      data:{response_payload:{...recoverablePhotoDeck(),
        outfits:recoverablePhotoDeck().outfits.map((look,i)=>i===1
          ?{...look,items:look.items.slice(0,3)}:look)}},
      error:null,
    });
    expect(await mod.recoverStylist6CloudResult('qa-native-paid-request-0001')).toBeNull();
    expect(mockInvoke).not.toHaveBeenCalled();
  });
  test('cancelled, disabled or malformed id never reads cached private customer data',async()=>{
    (globalThis as any).__DEV__=true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE='true';
    const module=loadDevModule();
    const cancelled=new AbortController();cancelled.abort();
    expect(await module.recoverStylist6CloudResult(
      'qa-native-paid-request-0001',{signal:cancelled.signal})).toBeNull();
    expect(await module.recoverStylist6CloudResult('../other-customer')).toBeNull();
    expect(mockFrom).not.toHaveBeenCalled();
    (globalThis as any).__DEV__=false;
    process.env.EXPO_PUBLIC_STYLIST6_BETA='false';
    const alwaysOn=loadDevModule();
    expect(alwaysOn.STYLIST6_CLOUD_ENABLED).toBe(true);
  });

  test('cloud versions are recognized only with the stylist-6-cloud prefix', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();
    expect(mod.isStylist6CloudVersion('stylist-6-cloud-staging-1')).toBe(true);
    expect(mod.isStylist6CloudVersion('stylist-6-dev-local-20261111-r2')).toBe(false);
    expect(mod.isStylist6CloudVersion('stylist-5-editorial-v2-rc-20261109-r2')).toBe(false);
    expect(mod.isStylist6CloudVersion(null)).toBe(false);
  });

  test('Render canary opt-in is dev-only, leaving every release on existing Vercel staging',()=>{
    process.env.EXPO_PUBLIC_STYLIST6_RENDER_CANARY='true';
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE='true';
    (globalThis as any).__DEV__=false;
    process.env.EXPO_PUBLIC_STYLIST6_BETA='true';
    process.env.EXPO_PUBLIC_APP_STAGE='testflight';
    expect(loadDevModule().STYLIST6_RENDER_CANARY_ENABLED).toBe(false);
    (globalThis as any).__DEV__=true;
    expect(loadDevModule().STYLIST6_RENDER_CANARY_ENABLED).toBe(true);
    delete process.env.EXPO_PUBLIC_STYLIST6_RENDER_CANARY;
    expect(loadDevModule().STYLIST6_RENDER_CANARY_ENABLED).toBe(false);
  });

  test('only explicitly opted-in dev simulator calls the separate Render function',async()=>{
    (globalThis as any).__DEV__=true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE='true';
    process.env.EXPO_PUBLIC_STYLIST6_RENDER_CANARY='true';
    mockInvoke.mockResolvedValue({data:{success:true,generationVersion:'stylist-6-cloud-staging-1',outfits:[]},error:null});
    const render=loadDevModule();
    await render.invokeStylist6Cloud({request:{style:'old_money',occasion:'Casual',brief:''}});
    expect(mockInvoke.mock.calls[0][0]).toBe('aiw-stylist6-node-render-staging');
    mockInvoke.mockClear();
    process.env.EXPO_PUBLIC_STYLIST6_RENDER_CANARY='false';
    const normal=loadDevModule();
    await normal.invokeStylist6Cloud({request:{style:'old_money',occasion:'Casual',brief:''}});
    expect(mockInvoke.mock.calls[0][0]).toBe('aiw-stylist6-node-staging');
  });

  test('cloud invoke stays on Stylist 6 even if EXPO_PUBLIC_STYLIST6_BETA=false in release builds', async () => {
    (globalThis as any).__DEV__ = false;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    process.env.EXPO_PUBLIC_STYLIST6_BETA = 'false';
    mockInvoke.mockResolvedValueOnce({data:{success:true,generationVersion:'stylist-6-cloud-staging-1',outfits:[]},error:null});
    const mod = loadDevModule();
    await mod.invokeStylist6Cloud({
      request: { style: 'classic', occasion: 'Work', brief: '' },
    });
    expect(mockInvoke).toHaveBeenCalledWith('aiw-stylist6-node-staging', expect.anything());
  });

  test('a non-2xx FunctionsHttpError surfaces the server code and stage, not a generic label', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Cloud } = loadDevModule();
    mockInvoke.mockResolvedValue({
      data: null,
      error: Object.assign(new Error('FunctionsHttpError'), {
        name: 'FunctionsHttpError',
        context: new Response(
          JSON.stringify({ success: false, code: 'anchor_not_found', stage: 'stylist6_admission' }),
          { status: 422 },
        ),
      }),
    });
    const failure: any = await invokeStylist6Cloud({
      request: { style: 'classic', occasion: 'Work', brief: '' },
    }).catch((error) => error);
    expect(failure?.name).toBe('OutfitGenerationFailure');
    expect(failure?.code).toBe('anchor_not_found');
    expect(failure?.stage).toBe('stylist6_admission');
  });

  test('lost HTTP response after a paid server run is classified as read-only recoverable transport',async()=>{
    (globalThis as any).__DEV__=true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE='true';
    const {invokeStylist6Cloud}=loadDevModule();
    mockInvoke.mockResolvedValueOnce({data:null,error:Object.assign(
      new Error('untrusted remote error text'),
      {name:'FunctionsFetchError'},
    )});
    await expect(invokeStylist6Cloud({request:{
      style:'classic',occasion:'Work',brief:'',
    }})).rejects.toMatchObject({
      code:'staging_compute_unavailable',stage:'stylist6_transport',
    });
    expect(mockInvoke).toHaveBeenCalledTimes(1);
    expect(mockFrom).not.toHaveBeenCalled();
  });

  test('an error response without a JSON body still fails with a transport-safe code', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Cloud } = loadDevModule();
    mockInvoke.mockResolvedValue({
      data: null,
      error: Object.assign(new Error('FunctionsHttpError'), {
        name: 'FunctionsHttpError',
        context: new Response('Bad Gateway', { status: 502 }),
      }),
    });
    const failure: any = await invokeStylist6Cloud({
      request: { style: 'classic', occasion: 'Work', brief: '' },
    }).catch((error) => error);
    expect(failure?.name).toBe('OutfitGenerationFailure');
    // No application body to read: the transport message is kept verbatim
    // instead of inventing a server verdict.
    expect(failure?.code).toBe('FunctionsHttpError');
  });

  test('a wrong-engine deck is rejected even when the transport succeeds', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Cloud } = loadDevModule();
    mockInvoke.mockResolvedValue({
      data: {
        success: true, generationVersion: 'stylist-5-editorial-v2-rc-20261109-r2', outfits: [],
      },
      error: null,
    });
    await expect(invokeStylist6Cloud({
      request: { style: 'classic', occasion: 'Work', brief: '' },
    })).rejects.toMatchObject({ code: 'stylist6_wrong_engine' });
  });

  test('an abort signal propagates to the transport invocation', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Cloud } = loadDevModule();
    const controller = new AbortController();
    mockInvoke.mockResolvedValue({ data: { success: true, generationVersion: 'stylist-6-cloud-staging-1', outfits: [] }, error: null });
    await invokeStylist6Cloud(
      { request: { style: 'classic', occasion: 'Work', brief: '' } },
      { signal: controller.signal },
    );
    expect(mockInvoke).toHaveBeenCalledTimes(1);
    const options = mockInvoke.mock.calls[0][1];
    expect(options?.signal).toBe(controller.signal);
  });

  test('stylist6Language normalizes the active i18n locale to a supported copy language', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { stylist6Language } = loadDevModule();
    expect(stylist6Language('en')).toBe('en');
    expect(stylist6Language('ru')).toBe('ru');
    expect(stylist6Language('uz')).toBe('uz');
    expect(stylist6Language('ru-RU')).toBe('ru');
    expect(stylist6Language('en-US')).toBe('en');
    expect(stylist6Language(undefined)).toBe('en');
    expect(stylist6Language('de')).toBe('en');
    expect(stylist6Language(42)).toBe('en');
  });

  test('the cloud request forwards the active language for localized deck copy', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { invokeStylist6Cloud } = loadDevModule();
    mockInvoke.mockResolvedValue({ data: { success: true, generationVersion: 'stylist-6-cloud-staging-1', outfits: [] }, error: null });
    await invokeStylist6Cloud({
      request: { style: 'classic', occasion: 'Work', brief: '', language: 'ru' },
    });
    expect(mockInvoke).toHaveBeenCalledTimes(1);
    const [, invokeOptions] = mockInvoke.mock.calls[0];
    expect(invokeOptions?.body?.request?.language).toBe('ru');
  });

  test('cloud deck acceptance is source-aware and never repairs', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { acceptStylist6CloudDeck } = loadDevModule();
    const shop = (id: string, macroCategory: string, extra: Record<string, unknown> = {}) => ({
      id, macroCategory, name: `${macroCategory} ${id}`, imageUrl: `https://example.com/${id}.jpg`,
      isShopItem: true, isWardrobe: false, price: 100, currency: 'USD', shopUrl: `https://example.com/buy/${id}`, ...extra,
    });
    const owned = (id: string, macroCategory: string) => ({
      id, macroCategory, name: `${macroCategory} ${id}`, imageUrl: `https://example.com/${id}.jpg`,
      isShopItem: false, isWardrobe: true, price: null, currency: null, shopUrl: null,
    });
    const look = (...items: Record<string, unknown>[]) => ({ id: 'look', items });
    // catalog: a shop deck passes; one owned piece rejects the look.
    expect(acceptStylist6CloudDeck([look(shop('t', 'top'), shop('o', 'outerwear'), shop('b', 'bottom'), shop('s', 'shoes'))], 'catalog').accepted).toHaveLength(1);
    expect(acceptStylist6CloudDeck([look(owned('t', 'top'), shop('o', 'outerwear'), shop('b', 'bottom'), shop('s', 'shoes'))], 'catalog').rejections).toMatchObject({ source_or_anchor: 1 });
    // wardrobe: owned pieces pass; shop pieces reject.
    expect(acceptStylist6CloudDeck([look(owned('t', 'top'), owned('b', 'bottom'), owned('s', 'shoes'))], 'wardrobe').accepted).toHaveLength(1);
    expect(acceptStylist6CloudDeck([look(owned('t', 'top'), owned('b', 'bottom'), shop('s', 'shoes'))], 'wardrobe').rejections).toMatchObject({ source_or_anchor: 1 });
    // mixed: both provenances coexist, shop pieces keep the merchant contract.
    expect(acceptStylist6CloudDeck([look(owned('t', 'top'), shop('o', 'outerwear'), owned('b', 'bottom'), shop('s', 'shoes'))], 'mixed').accepted).toHaveLength(1);
    expect(acceptStylist6CloudDeck(
      [look(owned('t', 'top'), shop('o', 'outerwear', { price: null, currency: null }), owned('b', 'bottom'), shop('s', 'shoes'))],
      'mixed',
    ).rejections).toMatchObject({ source_or_anchor: 1 });
    // Structure is still enforced exactly like the local bridge deck.
    expect(acceptStylist6CloudDeck([look(shop('a', 'top'), shop('b', 'top'), shop('c', 'bottom'))], 'catalog').rejections).toMatchObject({ structure: 1 });
  });
  test('owner reproduction: complete three-look cloud catalog deck survives unchanged', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { acceptStylist6CloudDeck } = loadDevModule();
    const roles = ['top', 'outerwear', 'bottom', 'shoes'];
    const outfits = ['a', 'b', 'c'].map((lookId) => ({
      id: `stylist6-${lookId}`,
      items: roles.map(role => ({
        id: `sku-${lookId}-${role}`, macroCategory: role,
        name: `${lookId} ${role}`, imageUrl: `https://merchant.example/${lookId}/${role}.jpg`,
        isShopItem: true, isWardrobe: false,
        shopUrl: `https://merchant.example/product/${lookId}-${role}`,
        price: 100, currency: 'UZS',
      })),
    }));
    const result = acceptStylist6CloudDeck(outfits, 'catalog');
    expect(result.rejections).toEqual({});
    expect(result.accepted).toHaveLength(3);
    expect(result.accepted).toEqual(outfits);
    expect(result.accepted.map((look: any) => look.items.map((item: any) => item.id))).toEqual(
      outfits.map(look => look.items.map(item => item.id)),
    );
  });

  test('applyStylist6CloudBudgetFx attaches valid CBU snapshot and fails closed on tampered snapshots', () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const { applyStylist6CloudBudgetFx } = loadDevModule();
    const { parseCbuBudgetRates } = require('../../src/domain/budgetFx');
    const now = Date.now();
    const uzToday = new Date(now + 5 * 3600_000);
    const dd = String(uzToday.getUTCDate()).padStart(2, '0');
    const mm = String(uzToday.getUTCMonth() + 1).padStart(2, '0');
    const cbuDate = `${dd}.${mm}.${uzToday.getUTCFullYear()}`;
    const snapshot = parseCbuBudgetRates([
      { Ccy: 'USD', Nominal: '1', Rate: '12800', Date: cbuDate },
      { Ccy: 'EUR', Nominal: '1', Rate: '13800', Date: cbuDate },
      { Ccy: 'GBP', Nominal: '1', Rate: '16200', Date: cbuDate },
    ], now);
    const budget = { amount: 2_500_000, currency: 'UZS' };

    const enriched = applyStylist6CloudBudgetFx(budget, { active: true, snapshot });
    expect(enriched?.fx?.snapshot.id).toBe(snapshot.id);

    const inactive = applyStylist6CloudBudgetFx(enriched, { active: false, reason: 'fx_unavailable' });
    expect(inactive?.fx).toBeUndefined();
    expect(inactive?.amount).toBe(2_500_000);
    expect(inactive?.currency).toBe('UZS');

    for (const badConv of [
      { active: true },
      { active: true, snapshot: { ...snapshot, id: 'CBU:tampered' } },
    ]) {
      let caught: any;
      try {
        applyStylist6CloudBudgetFx(budget, badConv);
      } catch (err) {
        caught = err;
      }
      expect(caught?.name).toBe('OutfitGenerationFailure');
      expect(caught?.translationKey).toBe('outfitMaker.budgetRatesUnavailable');
      expect(caught?.code).toBe('budget_rates_unavailable');
    }
  });

});


describe('Stylist 6 bounded catalog rotation without global SKU starvation',()=>{
  test('collects last 4 rotationDecks (or fallback older+previous), preserves recency, excludes anchor',()=>{
    const { stylist6CloudRecentExclusions }=loadDevModule();
    const h={
      rotationDecks:[
        {productKeys:['id:deck-0-dropped']},
        {productKeys:['id:deck-1-kept','id:shared-id']},
        {productKeys:['id:deck-2-kept']},
        {productKeys:['id:deck-3-kept','id:locked-anchor']},
        {productKeys:['id:deck-4-kept','id:shared-id','url:https://example.com/img.jpg']},
      ],
      previousDeckProductKeys:['id:legacy-prev'],
      olderRecentProductKeys:['id:legacy-older'],
    };
    expect(stylist6CloudRecentExclusions(h,'locked-anchor'))
      .toEqual(['deck-1-kept','deck-2-kept','deck-3-kept','deck-4-kept','shared-id']);
    // Fallback when rotationDecks is empty/absent: uses last 120 of olderRecentProductKeys + previousDeckProductKeys
    expect(stylist6CloudRecentExclusions({
      previousDeckProductKeys:['id:top-fresh','id:shoe-fresh','id:locked-anchor'],
      olderRecentProductKeys:Array.from({length:150},(_,i)=>'id:older-'+i).slice(0,2),
    },'locked-anchor')).toEqual(['older-0','older-1','top-fresh','shoe-fresh']);
  });
  test('bounded exclusions cap at 48 newest IDs across 4 decks without exhausting catalog',()=>{
    const {stylist6CloudRecentExclusions}=loadDevModule();
    const raw=Array.from({length:150},(_,i)=>'id:recent-'+i);
    const ids=stylist6CloudRecentExclusions({previousDeckProductKeys:raw});
    expect(ids).toHaveLength(48);
    expect(ids[0]).toBe('recent-102');
    expect(ids.at(-1)).toBe('recent-149');
    expect(stylist6CloudRecentExclusions(null)).toEqual([]);
    expect(stylist6CloudRecentExclusions({
      previousDeckProductKeys:['id:', 'id:   ', 'garbage', 'id:'+ 'x'.repeat(220), 'id:good'],
    })).toEqual(['good']);
  });
  test('stylist6CloudRecentImageUrls and stylist6CloudRecentProductNames extract i:/n: keys, exclude anchor, cap at 48',()=>{
    const {
      stylist6CloudRecentImageUrls,
      stylist6CloudRecentProductNames,
      buildStylist6BridgeBody,
    }=loadDevModule();
    const h={
      rotationDecks:[
        {productKeys:['i:https://cdn.example.com/old.jpg','n:old shirt']},
        {productKeys:['i:https://cdn.example.com/a.jpg','n:linen shirt']},
        {productKeys:['i:https://cdn.example.com/b.jpg','n:navy blazer']},
        {productKeys:['i:https://cdn.example.com/anchor.jpg','n:anchor tee']},
        {productKeys:['i:https://cdn.example.com/a.jpg','i:https://cdn.example.com/c.jpg','n:linen shirt','n:penny loafer']},
      ],
    };
    expect(stylist6CloudRecentImageUrls(h,'https://cdn.example.com/anchor.jpg'))
      .toEqual(['https://cdn.example.com/b.jpg','https://cdn.example.com/a.jpg','https://cdn.example.com/c.jpg']);
    expect(stylist6CloudRecentProductNames(h,'anchor tee'))
      .toEqual(['navy blazer','linen shirt','penny loafer']);

    const many=Array.from({length:70},(_,i)=>`i:https://cdn.example.com/${i}.jpg`);
    const manyNames=Array.from({length:70},(_,i)=>`n:product ${i}`);
    const imgs=stylist6CloudRecentImageUrls({previousDeckProductKeys:many});
    const names=stylist6CloudRecentProductNames({previousDeckProductKeys:manyNames});
    expect(imgs).toHaveLength(48);
    expect(imgs[0]).toBe('https://cdn.example.com/22.jpg');
    expect(imgs.at(-1)).toBe('https://cdn.example.com/69.jpg');
    expect(names).toHaveLength(48);
    expect(names[0]).toBe('product 22');
    expect(names.at(-1)).toBe('product 69');

    const body=buildStylist6BridgeBody({
      request:{
        style:'classic',
        occasion:'work',
        brief:'clean look',
        excludeImageUrls:['https://cdn.example.com/A.jpg'],
        excludeProductNames:['Navy Blazer'],
      },
      catalogRows:[],
    });
    expect(body.request.excludeImageUrls).toEqual(['https://cdn.example.com/A.jpg']);
    expect(body.request.excludeProductNames).toEqual(['Navy Blazer']);
  });
});


describe('photo-editor curated partial deck honesty',()=>{
  it('recognizes a deliberate AI-edited two-look deck without claiming only two were visually approved',()=>{
    const {stylist6CuratedPartial}=loadDevModule();
    const response={
      success:true,status:'partial',generationVersion:'stylist-6-cloud-staging-1',
      visualStatus:'NVIDIA_APPLIED',
      outfits:Array.from({length:2},(_,i)=>({
        id:'outfit_'+(i+1),fashionDiagnostics:{visualVerdict:'JUDGED'},
      })),
      visualReceipt:{visualApproval:'verified_partial',displayedJudged:2,displayedLooks:2},
      diagnostics:{visualReviewCoverage:{approved:4},
        modelFashionSelection:{photoEditorial:{status:'applied',chosen:2,
          eligibleTriples:2}}},
    };
    expect(stylist6CuratedPartial(response,2)).toBe(true);
    expect(stylist6CuratedPartial(response,1)).toBe(false);
    expect(stylist6CuratedPartial({...response,
      diagnostics:{modelFashionSelection:{photoEditorial:{status:'timeout',chosen:0}}}},2)).toBe(false);
    expect(stylist6CuratedPartial({...response,
      visualReceipt:{...response.visualReceipt,displayedJudged:1}},2)).toBe(false);
  });
});

describe('Stylist 6 personalization payload forwarding & sanitization', () => {
  const mockInvoke = jest.fn();
  beforeEach(() => {
    mockInvoke.mockReset();
    jest.resetModules();
    jest.doMock('../../lib/supabase', () => ({
      supabase: {
        auth: { getSession: async () => ({ data: { session: { access_token: 'test-token' } } }) },
        functions: { invoke: mockInvoke },
        from: jest.fn(),
      },
    }));
  });

  test('normalizes style colors (#0A1931 -> navy, gray -> grey), presentation, and owned wardrobe summary', () => {
    const mod = loadDevModule();
    expect(mod.normalizeStylistColorToken('#0A1931')).toBe('navy');
    expect(mod.normalizeStylistColorToken('gray')).toBe('grey');
    expect(mod.normalizeStylist6Preferences({
      favoriteColors: ['#0A1931', 'gray', 'navy'],
      avoidColors: ['#0a1931', 'pink'],
      dislikedPatterns: ['Animal', 'floral'],
      fitPreference: 'fitted',
    })).toEqual({
      favoriteColors: ['navy', 'grey'],
      avoidColors: ['navy', 'pink'],
      dislikedPatterns: ['animal', 'floral'],
      fitPreference: 'fitted',
    });

    expect(mod.deriveStylist6Presentation('male')).toBe('menswear');
    expect(mod.deriveStylist6Presentation('female')).toBe('womenswear');
    expect(mod.deriveStylist6Presentation('other')).toBe('unisex');
    expect(mod.deriveStylist6Presentation('prefer_not_to_say')).toBeUndefined();

    const summary = mod.summarizeOwnedWardrobeForStylist6([
      { primaryColor: '#0A1931', category: 'outerwear', brand: 'Massimo Dutti', occasions: ['work'] },
      { primaryColor: 'gray', category: 'bottom', brand: 'Massimo Dutti', occasions: ['work'] },
      { primaryColor: 'white', category: 'top', brand: 'Uniqlo', occasions: ['casual'] },
    ]);
    expect(summary).toEqual({
      totalItems: 3,
      dominantColors: ['grey', 'navy', 'white'],
      dominantCategories: ['bottom', 'outerwear', 'top'],
      topBrands: ['Massimo Dutti', 'Uniqlo'],
      formalityMix: { smart: 0.67, casual: 0.33 },
    });
    expect(mod.summarizeOwnedWardrobeForStylist6([])).toBeUndefined();
  });

  test('forwards personalization fields cleanly and omits PII, empty fields, and unconsented appearance data', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();
    mockInvoke.mockResolvedValue({
      data: { success: true, generationVersion: 'stylist-6-cloud-staging-1', outfits: [] },
      error: null,
    });

    const validSha = 'a'.repeat(64);
    await mod.invokeStylist6Cloud({
      request: {
        style: 'classic',
        occasion: 'Work',
        brief: 'Client presentation',
        presentation: 'menswear',
        bodyProfile: {
          gender: 'male',
          heightCm: 182,
          weightKg: 78,
          bodyType: 'mesomorph',
          measurements: { chest: 102, waist: 82 },
          fitPreference: 'fitted',
          // Hostile PII properties must be stripped
          ...({ userId: 'secret-user', email: 'private@example.com', photoUrl: 'https://private/selfie.jpg' } as any),
        },
        appearanceProfile: {
          consentGranted: true,
          skinUndertone: 'warm',
          skinDepth: 'medium',
          contrastLevel: 'medium',
          colorSeason: 'deep_autumn',
          flatteringColors: ['#0A1931', 'olive'],
          avoidColors: ['neon'],
          metalTone: 'gold',
          photoSha256: validSha,
          ...({ photoUrl: 'https://private/selfie.jpg' } as any),
        },
        ownedWardrobeSummary: {
          totalItems: 14,
          dominantColors: ['#0A1931', 'beige'],
          dominantCategories: ['top', 'bottom'],
          topBrands: ['Zara'],
          formalityMix: { smart: 0.6, casual: 0.4 },
        },
        dislikedPatterns: ['Animal', 'animal', ''],
      },
    });

    const sentRequest = mockInvoke.mock.calls[0][1].body.request;
    expect(sentRequest.presentation).toBe('menswear');
    expect(sentRequest.bodyProfile).toEqual({
      gender: 'male',
      heightCm: 182,
      weightKg: 78,
      bodyType: 'mesomorph',
      measurements: { chest: 102, waist: 82 },
      fitPreference: 'fitted',
    });
    expect(sentRequest.bodyProfile.userId).toBeUndefined();
    expect(sentRequest.bodyProfile.email).toBeUndefined();
    expect(sentRequest.bodyProfile.photoUrl).toBeUndefined();
    expect(sentRequest.appearanceProfile).toEqual({
      consentGranted: true,
      skinUndertone: 'warm',
      skinDepth: 'medium',
      contrastLevel: 'medium',
      colorSeason: 'deep_autumn',
      flatteringColors: ['navy', 'olive'],
      avoidColors: ['neon'],
      metalTone: 'gold',
      photoSha256: validSha,
    });
    expect(sentRequest.appearanceProfile.photoUrl).toBeUndefined();
    expect(sentRequest.ownedWardrobeSummary).toEqual({
      totalItems: 14,
      dominantColors: ['navy', 'beige'],
      dominantCategories: ['top', 'bottom'],
      topBrands: ['Zara'],
      formalityMix: { smart: 0.6, casual: 0.4 },
    });
    expect(sentRequest.dislikedPatterns).toEqual(['animal']);

    // Without consentGranted=true, appearanceProfile is completely omitted!
    mockInvoke.mockClear();
    await mod.invokeStylist6Cloud({
      request: {
        style: 'classic',
        occasion: 'Work',
        brief: '',
        appearanceProfile: {
          consentGranted: false,
          skinUndertone: 'cool',
          colorSeason: 'winter',
        },
        dislikedPatterns: [],
      },
    });
    const unconsentedReq = mockInvoke.mock.calls[0][1].body.request;
    expect(unconsentedReq.appearanceProfile).toBeUndefined();
    expect(unconsentedReq.dislikedPatterns).toBeUndefined();
    expect(unconsentedReq.bodyProfile).toBeUndefined();
    expect(unconsentedReq.ownedWardrobeSummary).toBeUndefined();
  });
});

describe('Stylist 6 surgical slot swap & opt-in appearance analysis helpers', () => {
  const mockInvoke = jest.fn();
  beforeEach(() => {
    mockInvoke.mockReset();
    jest.resetModules();
    jest.doMock('../../lib/supabase', () => ({
      supabase: {
        auth: { getSession: async () => ({ data: { session: { access_token: 'session-token' } } }) },
        functions: { invoke: mockInvoke },
        from: jest.fn(),
      },
    }));
  });

  const makeShopItem = (id: string, macroCategory: string, extra: Record<string, unknown> = {}) => ({
    id,
    macroCategory,
    name: `${macroCategory} ${id}`,
    imageUrl: `https://merchant.example/${id}.jpg`,
    image: `https://merchant.example/${id}.jpg`,
    isShopItem: true,
    isWardrobe: false,
    price: 120,
    currency: 'USD',
    shopUrl: `https://merchant.example/buy/${id}`,
    ...extra,
  });

  const baseLook = () => ({
    id: 'outfit_1',
    items: [
      makeShopItem('sku-top-1', 'top'),
      makeShopItem('sku-outer-1', 'outerwear'),
      makeShopItem('sku-bottom-1', 'bottom'),
      makeShopItem('sku-shoes-1', 'shoes'),
    ],
  });

  test('requestStylist6SlotSwap calls action=swap_slot and verifies a strict 4-SKU replacement', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();
    const swappedLook = {
      id: 'outfit_1',
      items: [
        makeShopItem('sku-top-1', 'top'),
        makeShopItem('sku-outer-1', 'outerwear'),
        makeShopItem('sku-bottom-1', 'bottom'),
        makeShopItem('sku-shoes-2', 'shoes', { price: 145 }),
      ],
    };
    mockInvoke.mockResolvedValue({
      data: {
        success: true,
        sourceMode: 'catalog',
        generationVersion: 'stylist-6-cloud-staging-1',
        outfit: swappedLook,
      },
      error: null,
    });

    const res = await mod.requestStylist6SlotSwap({
      outfit: baseLook(),
      targetSlot: 'shoes',
      reason: 'Prefer suede loafers',
      context: { style: 'classic', occasion: 'Work', presentation: 'menswear', sourceMode: 'catalog' },
      excludedIds: ['sku-shoes-0'],
      authToken: 'explicit-token',
    });

    expect(mockInvoke).toHaveBeenCalledTimes(1);
    const [, invokeOpts] = mockInvoke.mock.calls[0];
    expect(invokeOpts.headers).toEqual({ Authorization: 'Bearer explicit-token' });
    expect(invokeOpts.body).toMatchObject({
      action: 'swap_slot',
      targetSlot: 'shoes',
      reason: 'Prefer suede loafers',
      excludedIds: ['sku-shoes-0', 'sku-shoes-1'],
      context: { style: 'classic', occasion: 'Work', presentation: 'menswear', sourceMode: 'catalog' },
    });
    expect(res.swappedSlot).toBe('shoes');
    expect(res.previousItemId).toBe('sku-shoes-1');
    expect(res.replacementItem.id).toBe('sku-shoes-2');
    expect(res.outfit.items).toHaveLength(4);
  });

  test('requestStylist6SlotSwap fails closed when response drops a SKU, returns same SKU, or alters locked slots', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();

    // 1. Only 3 items returned in catalog mode
    mockInvoke.mockResolvedValueOnce({
      data: {
        success: true,
        sourceMode: 'catalog',
        outfit: { id: 'outfit_1', items: baseLook().items.slice(0, 3) },
      },
      error: null,
    });
    await expect(mod.requestStylist6SlotSwap({
      outfit: baseLook(),
      targetSlot: 'shoes',
    })).rejects.toMatchObject({ code: 'stylist6_swap_invalid_outfit' });

    // 2. Returned the exact same shoe SKU
    mockInvoke.mockResolvedValueOnce({
      data: {
        success: true,
        sourceMode: 'catalog',
        outfit: baseLook(),
      },
      error: null,
    });
    await expect(mod.requestStylist6SlotSwap({
      outfit: baseLook(),
      targetSlot: 'shoes',
    })).rejects.toMatchObject({ code: 'stylist6_swap_invalid_outfit' });

    // 3. Silently changed a locked non-target slot (outerwear)
    mockInvoke.mockResolvedValueOnce({
      data: {
        success: true,
        sourceMode: 'catalog',
        outfit: {
          id: 'outfit_1',
          items: [
            makeShopItem('sku-top-1', 'top'),
            makeShopItem('sku-outer-MUTATED', 'outerwear'),
            makeShopItem('sku-bottom-1', 'bottom'),
            makeShopItem('sku-shoes-2', 'shoes'),
          ],
        },
      },
      error: null,
    });
    await expect(mod.requestStylist6SlotSwap({
      outfit: baseLook(),
      targetSlot: 'shoes',
    })).rejects.toMatchObject({ code: 'stylist6_swap_invalid_outfit' });
  });

  test('requestStylist6AppearanceAnalysis enforces opt-in consent before any network call and sanitizes output', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();

    const denied = await mod.requestStylist6AppearanceAnalysis({
      photoUrl: 'https://cdn.example/selfie.jpg',
      consentGranted: false,
    });
    expect(denied).toEqual({ status: 'consent_required', appearance: null });
    expect(mockInvoke).not.toHaveBeenCalled();

    await expect(mod.requestStylist6AppearanceAnalysis({
      photoUrl: 'http://insecure.example/selfie.jpg',
      consentGranted: true,
    })).rejects.toMatchObject({ code: 'invalid_stylist6_request' });

    const sha = 'b'.repeat(64);
    mockInvoke.mockResolvedValueOnce({
      data: {
        success: true,
        appearance: {
          consentGranted: true,
          skinUndertone: 'Cool',
          colorSeason: 'True Winter',
          flatteringColors: ['#0A1931', 'white'],
          metalTone: 'silver',
          photoSha256: sha,
          rawPhotoBytes: 'MUST_BE_STRIPPED',
        },
      },
      error: null,
    });

    const analyzed = await mod.requestStylist6AppearanceAnalysis({
      photoUrl: 'https://cdn.example/selfie.jpg',
      consentGranted: true,
      authToken: 'tok-123',
    });
    expect(mockInvoke).toHaveBeenCalledTimes(1);
    expect(mockInvoke.mock.calls[0][1].body).toEqual({
      action: 'analyze_appearance',
      photoUrl: 'https://cdn.example/selfie.jpg',
      consentGranted: true,
    });
    expect(analyzed).toEqual({
      status: 'analyzed',
      appearance: {
        consentGranted: true,
        skinUndertone: 'cool',
        colorSeason: 'true winter',
        flatteringColors: ['navy', 'white'],
        metalTone: 'silver',
        photoSha256: sha,
      },
    });
  });

  test('requestStylist6SlotSwap stays enabled on Stylist 6, surfaces timeouts, and buildStylist6BridgeBody sanitizes personalization', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();

    // Timeout handling
    mockInvoke.mockImplementationOnce((_fn: string, opts: { signal?: AbortSignal }) => new Promise((_resolve, reject) => {
      opts?.signal?.addEventListener('abort', () => {
        const err = new Error('Aborted');
        err.name = 'AbortError';
        reject(err);
      });
    }));
    await expect(mod.requestStylist6SlotSwap({
      outfit: baseLook(),
      targetSlot: 'shoes',
      timeoutMs: 500,
    })).rejects.toMatchObject({ code: 'request_timeout', stage: 'stylist6_swap' });

    // Local bridge also forwards sanitized personalization & omits unconsented appearance
    const bridgeBody = mod.buildStylist6BridgeBody({
      request: {
        style: 'classic',
        occasion: 'Work',
        brief: '',
        presentation: 'womenswear',
        bodyProfile: { gender: 'female', heightCm: 168, fitPreference: 'balanced' },
        appearanceProfile: { consentGranted: false, skinUndertone: 'warm' },
        dislikedPatterns: ['Plaid', 'plaid'],
      },
      catalogRows: [],
    });
    expect(bridgeBody.request.presentation).toBe('womenswear');
    expect(bridgeBody.request.bodyProfile).toEqual({ gender: 'female', heightCm: 168, fitPreference: 'balanced' });
    expect(bridgeBody.request.appearanceProfile).toBeUndefined();
    expect(bridgeBody.request.dislikedPatterns).toEqual(['plaid']);
  });
});

describe('Stylist 6 V3 simulator bridge defaults, local swap/appearance routing & editorial parsing', () => {
  const mockInvoke = jest.fn();
  beforeEach(() => {
    mockInvoke.mockReset();
    jest.resetModules();
    jest.doMock('../../lib/supabase', () => ({
      supabase: {
        auth: { getSession: async () => ({ data: { session: { access_token: 'session-token' } } }) },
        functions: { invoke: mockInvoke },
        from: jest.fn(),
      },
    }));
  });

  const makeShopItem = (id: string, macroCategory: string, extra: Record<string, unknown> = {}) => ({
    id,
    macroCategory,
    name: `${macroCategory} ${id}`,
    brand: 'Canali',
    imageUrl: `https://merchant.example/${id}.jpg`,
    image: `https://merchant.example/${id}.jpg`,
    isShopItem: true,
    isWardrobe: false,
    price: 180,
    currency: 'USD',
    shopUrl: `https://merchant.example/buy/${id}`,
    ...extra,
  });

  const devLook = () => ({
    id: 'outfit_1',
    engineVersion: 'stylist-6-dev-local-20261119',
    items: [
      makeShopItem('sku-top-1', 'top'),
      makeShopItem('sku-outer-1', 'outerwear'),
      makeShopItem('sku-bottom-1', 'bottom'),
      makeShopItem('sku-shoes-1', 'shoes'),
    ],
  });

  test('defaultStylist6DevEngine selects stylist6cloud by default across dev and production, and allows explicit local bridge default', () => {
    (globalThis as any).__DEV__ = true;
    delete process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE;
    delete process.env.EXPO_PUBLIC_STYLIST6_LOCAL_DEFAULT;
    let mod = loadDevModule();
    expect(mod.defaultStylist6DevEngine()).toBe('stylist6cloud');
    expect(mod.STYLIST6_DEFAULT_VISUAL_ENABLED).toBe(true);

    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    process.env.EXPO_PUBLIC_STYLIST6_LOCAL_DEFAULT = 'true';
    mod = loadDevModule();
    expect(mod.defaultStylist6DevEngine()).toBe('stylist6');
    expect(mod.STYLIST6_DEFAULT_VISUAL_ENABLED).toBe(true);
    expect(mod.STYLIST6_DEV_SWAP_URL).toBe('http://127.0.0.1:3127/swap-slot');
    expect(mod.STYLIST6_DEV_APPEARANCE_URL).toBe('http://127.0.0.1:3127/analyze-appearance');

    (globalThis as any).__DEV__ = false;
    delete process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE;
    delete process.env.EXPO_PUBLIC_STYLIST6_LOCAL_DEFAULT;
    delete process.env.EXPO_PUBLIC_STYLIST6_BETA;
    mod = loadDevModule();
    expect(mod.defaultStylist6DevEngine()).toBe('stylist6cloud');
    expect(mod.STYLIST6_DEFAULT_VISUAL_ENABLED).toBe(true);

    process.env.EXPO_PUBLIC_STYLIST6_BETA = 'false';
    mod = loadDevModule();
    expect(mod.defaultStylist6DevEngine()).toBe('stylist6cloud');
    expect(mod.STYLIST6_DEFAULT_VISUAL_ENABLED).toBe(true);
  });

  test('invokeStylist6Bridge forwards full personalization + visual flag and parses structured editorial notes', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();
    const validSha = 'c'.repeat(64);
    const fetchSpy = jest.spyOn(globalThis, 'fetch' as any).mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        generationVersion: 'stylist-6-dev-local-20261119',
        visualStatus: 'NVIDIA_APPLIED',
        outfits: [
          {
            ...devLook(),
            stylingNote: '  Crisp ivory poplin grounds the structured navy blazer.  ',
            whyItFlattersYou: '  Cool navy and charcoal sharpen your high-contrast palette.  ',
            colorStory: '  Navy · Ivory · Charcoal · Espresso  ',
            silhouetteFormula: '  Structured blazer over clean tapered trousers  ',
            stylingTips: ['  Leave the top collar button undone for ease.  ', ''],
          },
        ],
      }),
    } as any);

    const data = await mod.invokeStylist6Bridge({
      request: {
        style: 'old_money',
        occasion: 'Work',
        brief: 'Client board meeting',
        weather: { temp: 14, condition: 'clear' },
        budget: { amount: 1500, currency: 'USD' },
        preferences: { favoriteColors: ['navy'], fitPreference: 'tailored' },
        presentation: 'menswear',
        bodyProfile: {
          gender: 'male',
          heightCm: 184,
          weightKg: 80,
          bodyType: 'athletic',
          ...({ email: 'strip@example.com' } as any),
        },
        appearanceProfile: {
          consentGranted: true,
          skinUndertone: 'cool',
          contrastLevel: 'high',
          colorSeason: 'true_winter',
          flatteringColors: ['#0A1931', 'charcoal'],
          photoSha256: validSha,
          ...({ rawPhotoBytes: 'MUST_NOT_SEND' } as any),
        },
        ownedWardrobeSummary: {
          totalItems: 18,
          dominantColors: ['navy', 'white'],
          dominantCategories: ['top', 'bottom'],
          topBrands: ['Canali'],
          formalityMix: { smart: 0.7, casual: 0.3 },
        },
        dislikedPatterns: ['Leopard', 'leopard'],
        enableVisual: true,
      },
      catalogRows: [{ id: 'sku-top-1' }],
    });

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy.mock.calls[0][0]).toBe('http://127.0.0.1:3127/generate');
    const sent = JSON.parse(String((fetchSpy.mock.calls[0][1] as { body?: string })?.body || '{}'));
    expect(sent.request).toMatchObject({
      presentation: 'menswear',
      enableVisual: true,
      weather: { temp: 14, condition: 'clear' },
      budget: { amount: 1500, currency: 'USD' },
      preferences: { favoriteColors: ['navy'], fitPreference: 'tailored' },
      dislikedPatterns: ['leopard'],
      bodyProfile: { gender: 'male', heightCm: 184, weightKg: 80, bodyType: 'athletic' },
      appearanceProfile: {
        consentGranted: true,
        skinUndertone: 'cool',
        contrastLevel: 'high',
        colorSeason: 'true_winter',
        flatteringColors: ['navy', 'charcoal'],
        photoSha256: validSha,
      },
      ownedWardrobeSummary: {
        totalItems: 18,
        dominantColors: ['navy', 'white'],
        dominantCategories: ['top', 'bottom'],
        topBrands: ['Canali'],
        formalityMix: { smart: 0.7, casual: 0.3 },
      },
    });
    expect(sent.request.bodyProfile.email).toBeUndefined();
    expect(sent.request.appearanceProfile.rawPhotoBytes).toBeUndefined();

    expect(data.outfits[0]).toMatchObject({
      stylistNote: 'Crisp ivory poplin grounds the structured navy blazer.',
      whyItFlattersYou: 'Cool navy and charcoal sharpen your high-contrast palette.',
      colorStory: 'Navy · Ivory · Charcoal · Espresso',
      silhouetteFormula: 'Structured blazer over clean tapered trousers',
      stylingTips: ['Leave the top collar button undone for ease.'],
    });
  });

  test('requestStylist6SlotSwap routes to local dev bridge /swap-slot when engine=stylist6 or stylist-6-dev version', async () => {
    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const mod = loadDevModule();
    const swappedOutfit = {
      ...devLook(),
      stylistNote: 'Swapped to espresso suede loafers for softer tonal warmth.',
      whyItFlattersYou: 'Deep brown suede balances your warm tailoring palette.',
      colorStory: 'Navy · Cream · Espresso',
      silhouetteFormula: 'Tailored jacket + crisp trousers + suede loafers',
      stylingTips: ['Cuff trousers cleanly to show the loafer vamp.'],
      items: [
        makeShopItem('sku-top-1', 'top'),
        makeShopItem('sku-outer-1', 'outerwear'),
        makeShopItem('sku-bottom-1', 'bottom'),
        makeShopItem('sku-shoes-2', 'shoes', { price: 249, currency: 'GBP' }),
      ],
    };
    const fetchSpy = jest.spyOn(globalThis, 'fetch' as any).mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        sourceMode: 'catalog',
        generationVersion: 'stylist-6-dev-local-20261119',
        outfit: swappedOutfit,
      }),
    } as any);

    const result = await mod.requestStylist6SlotSwap({
      outfit: devLook(),
      targetSlot: 'shoes',
      engine: 'stylist6',
      context: { style: 'classic', occasion: 'Work', enableVisual: true, sourceMode: 'catalog' },
      excludedIds: ['sku-shoes-0'],
    });

    expect(mockInvoke).not.toHaveBeenCalled();
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy.mock.calls[0][0]).toBe('http://127.0.0.1:3127/swap-slot');
    const body = JSON.parse(String((fetchSpy.mock.calls[0][1] as { body?: string })?.body || '{}'));
    expect(body).toMatchObject({
      action: 'swap_slot',
      targetSlot: 'shoes',
      excludedIds: ['sku-shoes-0', 'sku-shoes-1'],
      context: { style: 'classic', occasion: 'Work', enableVisual: true, sourceMode: 'catalog' },
    });
    expect(result.replacementItem.id).toBe('sku-shoes-2');
    expect(result.previousItemId).toBe('sku-shoes-1');
    expect(result.outfit.stylistNote).toBe('Swapped to espresso suede loafers for softer tonal warmth.');
    expect(result.outfit.silhouetteFormula).toBe('Tailored jacket + crisp trousers + suede loafers');

    // Also auto-routes to local bridge when engine is omitted on a stylist-6-dev outfit
    fetchSpy.mockClear();
    await mod.requestStylist6SlotSwap({
      outfit: devLook(),
      targetSlot: 'shoes',
    });
    expect(mockInvoke).not.toHaveBeenCalled();
    expect(fetchSpy).toHaveBeenCalledWith('http://127.0.0.1:3127/swap-slot', expect.anything());
  });

  test('requestStylist6SlotSwap & requestStylist6AppearanceAnalysis local routes fail closed in release builds and support local appearance analysis', async () => {
    (globalThis as any).__DEV__ = false;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const releaseMod = loadDevModule();
    const releaseFetch = jest.spyOn(globalThis, 'fetch' as any);
    await expect(releaseMod.requestStylist6SlotSwap({
      outfit: devLook(),
      targetSlot: 'shoes',
      engine: 'stylist6',
    })).rejects.toMatchObject({ code: 'stylist6_dev_disabled', stage: 'stylist6_swap' });
    await expect(releaseMod.requestStylist6AppearanceAnalysis({
      photoUrl: 'https://cdn.example/selfie.jpg',
      consentGranted: true,
      engine: 'stylist6',
    })).rejects.toMatchObject({ code: 'stylist6_dev_disabled', stage: 'stylist6_appearance' });
    expect(releaseFetch).not.toHaveBeenCalled();

    (globalThis as any).__DEV__ = true;
    process.env.EXPO_PUBLIC_STYLIST6_DEV_BRIDGE = 'true';
    const devMod = loadDevModule();
    const sha = 'd'.repeat(64);
    releaseFetch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => ({
        success: true,
        status: 'analyzed',
        appearance: {
          consentGranted: true,
          skinUndertone: 'Warm',
          contrastLevel: 'Medium',
          colorSeason: 'Soft Autumn',
          flatteringColors: ['#0A1931', 'olive'],
          metalTone: 'gold',
          photoSha256: sha,
          leakedField: 'DROP_ME',
        },
      }),
    } as any);

    const analyzed = await devMod.requestStylist6AppearanceAnalysis({
      photoUrl: 'https://cdn.example/selfie.jpg',
      consentGranted: true,
      engine: 'stylist6',
    });
    expect(mockInvoke).not.toHaveBeenCalled();
    expect(releaseFetch).toHaveBeenCalledWith('http://127.0.0.1:3127/analyze-appearance', expect.anything());
    expect(analyzed).toEqual({
      status: 'analyzed',
      appearance: {
        consentGranted: true,
        skinUndertone: 'warm',
        contrastLevel: 'medium',
        colorSeason: 'soft autumn',
        flatteringColors: ['navy', 'olive'],
        metalTone: 'gold',
        photoSha256: sha,
      },
    });
  });

  test('extractStylist6EditorialFields cleanly trims fields, maps stylingNote alias, and drops empty values', () => {
    const mod = loadDevModule();
    expect(mod.extractStylist6EditorialFields({
      stylingNote: '  Balanced smart-casual tailoring.  ',
      whyItFlattersYou: '  Structured shoulders frame your build.  ',
      colorStory: '  Stone · Navy · Chestnut  ',
      silhouetteFormula: '  Unstructured blazer + pleated trousers  ',
      stylingTips: '  Match leather belt to loafers.  ',
    })).toEqual({
      stylistNote: 'Balanced smart-casual tailoring.',
      whyItFlattersYou: 'Structured shoulders frame your build.',
      colorStory: 'Stone · Navy · Chestnut',
      silhouetteFormula: 'Unstructured blazer + pleated trousers',
      stylingTips: ['Match leather belt to loafers.'],
    });
    expect(mod.extractStylist6EditorialFields({
      stylistNote: '   ',
      whyItFlattersYou: '',
      stylingTips: ['', '   '],
    })).toEqual({});
  });
});


describe('Issue #1: best-match partial decks, dress outfits, and sparse wardrobe acceptance', () => {
  test('stylist6CloudCompletion accepts honest best-match partial decks while still rejecting unverified partials', () => {
    const { stylist6CloudCompletion } = loadDevModule();
    const look = { id: 'outfit_1', items: [{ id: 'w1', macroCategory: 'top' }] };

    expect(stylist6CloudCompletion({
      success: true,
      generationVersion: 'stylist-6-cloud-staging-1',
      status: 'partial',
      sourceMode: 'wardrobe',
      visualStatus: 'NVIDIA_NOT_RUN',
      diagnostics: { bestMatchFallback: true, inventoryLimited: true },
      outfits: [look],
    })).toBe('best_match_partial');

    expect(stylist6CloudCompletion({
      success: true,
      generationVersion: 'stylist-6-cloud-staging-1',
      status: 'partial',
      sourceMode: 'catalog',
      visualStatus: 'NVIDIA_EVALUATED_NO_CHANGE',
      visualReceipt: { visualApproval: 'best_match_fallback', displayedJudged: 0, displayedLooks: 2 },
      diagnostics: { bestMatchFallback: true, visualQualityFallback: true },
      outfits: [look, { ...look, id: 'outfit_2' }],
    })).toBe('best_match_partial');

    // Bare unverified partial without best-match/inventoryLimited contract stays rejected
    expect(stylist6CloudCompletion({
      success: true,
      generationVersion: 'stylist-6-cloud-staging-1',
      status: 'partial',
      visualStatus: 'NVIDIA_ABSTAINED',
      outfits: [look],
    })).toBeNull();
  });

  test('acceptStylist6CloudDeck accepts dress looks and sparse wardrobe partial-slot looks without relaxing safety invariants', () => {
    const { acceptStylist6CloudDeck } = loadDevModule();
    const owned = (id: string, macroCategory: string) => ({
      id,
      macroCategory,
      name: `${macroCategory} ${id}`,
      imageUrl: `https://example.com/${id}.jpg`,
      isShopItem: false,
      isWardrobe: true,
      price: null,
      currency: null,
      shopUrl: null,
    });

    // Dress + shoes (+ optional outerwear) accepted in wardrobe/mixed/catalog modes
    const dressLook = { id: 'dress_1', items: [owned('d1', 'dress'), owned('s1', 'shoes')] };
    const layeredDressLook = { id: 'dress_2', items: [owned('d1', 'dress'), owned('o1', 'outerwear'), owned('s1', 'shoes')] };
    expect(acceptStylist6CloudDeck([dressLook, layeredDressLook], 'wardrobe').accepted).toHaveLength(2);

    // Dress + bottom remains rejected
    const badDress = { id: 'bad_dress', items: [owned('d1', 'dress'), owned('b1', 'bottom'), owned('s1', 'shoes')] };
    expect(acceptStylist6CloudDeck([badDress], 'wardrobe').rejections).toMatchObject({ structure: 1 });

    // Sparse wardrobe look (top + bottom, 0 shoes) accepted ONLY when allowSparseWardrobe=true in wardrobe mode
    const noShoesLook = { id: 'sparse_1', items: [owned('t1', 'top'), owned('b1', 'bottom')] };
    expect(acceptStylist6CloudDeck([noShoesLook], 'wardrobe').accepted).toHaveLength(0);
    expect(acceptStylist6CloudDeck([noShoesLook], 'wardrobe', { allowSparseWardrobe: true }).accepted).toHaveLength(1);
    // Duplicate slot still rejected even under allowSparseWardrobe
    const dupSparse = { id: 'sparse_dup', items: [owned('t1', 'top'), owned('t2', 'top')] };
    expect(acceptStylist6CloudDeck([dupSparse], 'wardrobe', { allowSparseWardrobe: true }).rejections).toMatchObject({ structure: 1 });
  });
});
