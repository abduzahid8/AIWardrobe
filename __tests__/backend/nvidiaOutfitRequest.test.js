/** @jest-environment node */
const fs=require('fs'),path=require('path'),ts=require('typescript');
const {
  rankNvidiaLooks,
  rankCloudflareLooks,
  rankLooksWithFallback,
  nvidiaRankingBody,
  resolveNvidiaRankingModel,
  DEFAULT_NVIDIA_RANKING_MODEL,
  RETIRED_NVIDIA_RANKING_MODELS,
  NVIDIA_FALLBACK_RANKING_MODELS,
  DEFAULT_CLOUDFLARE_RANKING_MODEL,
  DEFAULT_OPENROUTER_RANKING_MODEL,
} = require('../../backend/supabase/functions/_shared/nvidiaLookRanking');
const root=process.env.NVIDIA_REQUEST_SOURCE_ROOT||path.resolve(__dirname,'../../backend/supabase/functions');
const source=fs.readFileSync(path.join(root,'generate-outfits/index.ts'),'utf8').replace(/^import .*\n/gm,'').replace(/\bexport\s+/g,'');
const compiled=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.None,target:ts.ScriptTarget.ES2022}}).outputText;
const api=new Function('serve','createClient','Deno',compiled+'\nreturn {macroCategory};')(()=>{},()=>{},{env:{get:()=>undefined}});
test.each(['meta/llama-3.2-11b-vision-instruct','nvidia/nemotron-3.5-lightning-30b-a3b'])('NVIDIA %s ranks real complete-look IDs once using supported JSON mode',async model=>{
 const ids=['look127','look208','look009'];
 const fetchMock=jest.fn(async()=>new Response(JSON.stringify({choices:[{finish_reason:'stop',message:{content:JSON.stringify({rankedLookIds:[...ids].reverse()})}}]})));
 const result=await rankNvidiaLooks('fixture-key',model,'Rank existing looks',{looks:ids.map(id=>({id}))},ids,fetchMock);
 expect(result.ids).toEqual([...ids].reverse());expect(result.attempt.status).toBe('ok');expect(fetchMock).toHaveBeenCalledTimes(1);
 const body=JSON.parse(fetchMock.mock.calls[0][1].body);
 expect(body.response_format).toEqual({type:'json_object'});expect(body.messages[0].content).toContain(JSON.stringify(ids));
 if(model.includes('nemotron'))expect(body.chat_template_kwargs).toEqual({enable_thinking:false});else expect(body.chat_template_kwargs).toBeUndefined();
});
test('a transport success with incomplete ranking remains a truthful deterministic fallback',async()=>{
 const fetchMock=jest.fn(async()=>new Response(JSON.stringify({choices:[{message:{content:'{"rankedLookIds":["look001","look002"]}'}}]})));
 const result=await rankNvidiaLooks('fixture-key','fixture-model','Rank',{},['look127','look208','look009'],fetchMock);
 expect(result.ids).toBeNull();expect(result.attempt).toMatchObject({status:'rank_contract_mismatch',expected:3,received:2,unknown:2});
 expect(JSON.stringify(result)).not.toContain('look001');expect(JSON.stringify(result)).not.toContain('fixture-key');
});
test.each([
 ['tops','upper_body','кроссовки ttnm light_runn_ltnu 10249949 01','shoes'],
 ['tops','upper_body','Жилет SLVSS FEATHERWEIGHT NYLON CHNNL','outerwear'],
 ['tops','upper_body','Джинсы SLIM','bottom'],
 ['bottoms','lower_body','Футболка CLASSIC TEE','top'],
 ['tops','upper_body','Белая рубашка','top'],
])('Russian catalog garment %s/%s/%s resolves to %s',(category,type,name,expected)=>{
 expect(api.macroCategory(category,type,name)).toBe(expected);
});
test('rank prompts cannot request product substitution or ungrounded example IDs',()=>{
 const prompt=nvidiaRankingBody('fixture-model','Rank',{},['look127','look009']).messages[0].content;
 expect(prompt).toContain('No product IDs');expect(prompt).not.toContain('look001');
});

test('retired NVIDIA ranking models auto-upgrade to active DEFAULT_NVIDIA_RANKING_MODEL', () => {
 expect(DEFAULT_NVIDIA_RANKING_MODEL).toBe('nvidia/nemotron-3.5-lightning-30b-a3b');
 expect(RETIRED_NVIDIA_RANKING_MODELS.has('meta/llama-3.2-11b-vision-instruct')).toBe(true);
 expect(RETIRED_NVIDIA_RANKING_MODELS.has('meta/llama-3.1-8b-instruct')).toBe(true);
 expect(NVIDIA_FALLBACK_RANKING_MODELS).toEqual([
   'nvidia/nemotron-3.5-lightning-30b-a3b',
   'nvidia/nemotron-3.5-super-vl-120b-a12b',
 ]);
 expect(resolveNvidiaRankingModel('meta/llama-3.2-11b-vision-instruct')).toBe(DEFAULT_NVIDIA_RANKING_MODEL);
 expect(resolveNvidiaRankingModel('meta/llama-3.1-8b-instruct')).toBe(DEFAULT_NVIDIA_RANKING_MODEL);
 expect(resolveNvidiaRankingModel('')).toBe(DEFAULT_NVIDIA_RANKING_MODEL);
 expect(resolveNvidiaRankingModel(null)).toBe(DEFAULT_NVIDIA_RANKING_MODEL);
 expect(resolveNvidiaRankingModel('nvidia/nemotron-3.5-super-vl-120b-a12b')).toBe('nvidia/nemotron-3.5-super-vl-120b-a12b');
});

test('rankLooksWithFallback auto-upgrades retired primary and fails over from primary NVIDIA to secondary NVIDIA 120B', async () => {
 const ids = ['look01', 'look02', 'look03'];
 const seenModels = [];
 const fetchMock = jest.fn(async (_url, init) => {
   const parsed = JSON.parse(init.body);
   seenModels.push(parsed.model);
   if (seenModels.length === 1) {
     return new Response('service unavailable', { status: 503 });
   }
   return new Response(JSON.stringify({
     choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ rankedLookIds: ['look03', 'look01', 'look02'] }) } }],
   }), { status: 200, headers: { 'Content-Type': 'application/json' } });
 });

 const result = await rankLooksWithFallback({
   nvidiaKey: 'nvapi-fixture-key',
   nvidiaModel: 'meta/llama-3.2-11b-vision-instruct',
   system: 'Rank looks',
   payload: { looks: ids },
   lookIds: ids,
   fetcher: fetchMock,
 });

 expect(seenModels).toEqual([
   'nvidia/nemotron-3.5-lightning-30b-a3b',
   'nvidia/nemotron-3.5-super-vl-120b-a12b',
 ]);
 expect(result.ids).toEqual(['look03', 'look01', 'look02']);
 expect(result.provider).toBe('nvidia');
 expect(result.model).toBe('nvidia/nemotron-3.5-super-vl-120b-a12b');
 expect(result.attempts.map((a) => `${a.provider}:${a.model}:${a.status}`)).toEqual([
   'nvidia:nvidia/nemotron-3.5-lightning-30b-a3b:503',
   'nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b:ok',
 ]);
});

test('rankLooksWithFallback fails over from NVIDIA outage to Cloudflare Workers AI proxy and validates IDs', async () => {
 const ids = ['lookA', 'lookB', 'lookC', 'lookD'];
 const calls = [];
 const fetchMock = jest.fn(async (url, init) => {
   calls.push({ url: String(url), headers: init.headers, body: JSON.parse(init.body) });
   if (String(url).includes('integrate.api.nvidia.com')) {
     return new Response('down', { status: 503 });
   }
   // Cloudflare proxy envelope with result.response and one duplicate repaired cleanly
   return new Response(JSON.stringify({
     result: { response: JSON.stringify({ rankedLookIds: ['lookC', 'lookA', 'lookC', 'lookD'] }) },
   }), { status: 200, headers: { 'Content-Type': 'application/json' } });
 });

 const result = await rankLooksWithFallback({
   nvidiaKey: 'nvapi-fixture-key',
   nvidiaModel: DEFAULT_NVIDIA_RANKING_MODEL,
   cloudflareProxyUrl: 'https://aiwardrobe-ai-proxy.example.workers.dev',
   cloudflareProxySecret: 'fixture-proxy-secret-1234',
   system: 'Rank looks',
   payload: { looks: ids },
   lookIds: ids,
   fetcher: fetchMock,
 });

 expect(result.provider).toBe('cloudflare');
 expect(result.model).toBe(DEFAULT_CLOUDFLARE_RANKING_MODEL);
 expect(result.ids).toEqual(['lookC', 'lookA', 'lookD', 'lookB']);
 expect(result.winningAttempt.status).toBe('repaired_hybrid');
 expect(result.winningAttempt.repaired).toBe(true);
 const cfCall = calls.find((c) => c.url.startsWith('https://aiwardrobe-ai-proxy.example.workers.dev/'));
 expect(cfCall).toBeDefined();
 expect(cfCall.headers['x-proxy-secret']).toBe('fixture-proxy-secret-1234');
 expect(result.attempts.map((a) => a.provider)).toEqual(['nvidia', 'nvidia', 'cloudflare']);
});

test('rankLooksWithFallback fails over to OpenRouter when NVIDIA and Cloudflare fail, and returns null when all fail', async () => {
 const ids = ['look1', 'look2', 'look3'];
 const openRouterFetch = jest.fn(async (url) => {
   if (String(url).includes('openrouter.ai')) {
     return new Response(JSON.stringify({
       choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ rankedLookIds: ['look2', 'look3', 'look1'] }) } }],
     }), { status: 200, headers: { 'Content-Type': 'application/json' } });
   }
   return new Response('unavailable', { status: 502 });
 });

 const orResult = await rankLooksWithFallback({
   nvidiaKey: 'nvapi-fixture-key',
   cloudflareProxyUrl: 'https://aiwardrobe-ai-proxy.example.workers.dev',
   cloudflareProxySecret: 'fixture-proxy-secret-1234',
   openrouterKey: 'sk-or-fixture-1234',
   system: 'Rank looks',
   payload: { looks: ids },
   lookIds: ids,
   fetcher: openRouterFetch,
 });

 expect(orResult.provider).toBe('openrouter');
 expect(orResult.model).toBe(DEFAULT_OPENROUTER_RANKING_MODEL);
 expect(orResult.ids).toEqual(['look2', 'look3', 'look1']);
 expect(orResult.attempts.map((a) => a.provider)).toEqual(['nvidia', 'nvidia', 'cloudflare', 'openrouter']);

 const allFailFetch = jest.fn(async () => new Response('down', { status: 503 }));
 const allFail = await rankLooksWithFallback({
   nvidiaKey: 'nvapi-fixture-key',
   cloudflareProxyUrl: 'https://aiwardrobe-ai-proxy.example.workers.dev',
   cloudflareProxySecret: 'fixture-proxy-secret-1234',
   openrouterKey: 'sk-or-fixture-1234',
   system: 'Rank looks',
   payload: { looks: ids },
   lookIds: ids,
   fetcher: allFailFetch,
 });

 expect(allFail.ids).toBeNull();
 expect(allFail.provider).toBeNull();
 expect(allFail.model).toBeNull();
 expect(allFail.winningAttempt).toBeNull();
 expect(allFail.attempts.map((a) => `${a.provider}:${a.status}`)).toEqual([
   'nvidia:503',
   'nvidia:503',
   'cloudflare:503',
   'openrouter:503',
 ]);
});

test('rankCloudflareLooks fails closed cleanly when unconfigured', async () => {
 const res = await rankCloudflareLooks('http://insecure.example', 'secret', 'Rank', {}, ['look1']);
 expect(res.ids).toBeNull();
 expect(res.attempt).toEqual({
   provider: 'cloudflare',
   model: DEFAULT_CLOUDFLARE_RANKING_MODEL,
   status: 'unconfigured',
 });
});
