import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AI_PROVIDER_ROUTER_VERSION,
  DEFAULT_KIMI_VISION_MODEL,
  DEFAULT_NVIDIA_VISION_MODEL,
  DEFAULT_NVIDIA_TEXT_MODEL,
  DEFAULT_OPENROUTER_VISION_MODEL,
  DEFAULT_GEMINI_VISION_MODEL,
  DEFAULT_GEMMA_VISION_MODEL,
  PROVIDER_ENDPOINTS,
  createProviderRouter,
  getSharedProviderRouter,
  createCircuitBreaker,
  createAdaptiveSemaphore,
  normalizeProviderPayload,
  resolveModelSpec,
  callVisionModel,
  callTextModel,
  selectCrossLabModel,
  getProviderHealth,
  resetDefaultProviderRouter,
} from './ai_provider_router.mjs';

const NVIDIA_KEY = 'nvapi-test-router-key-0123456789abcdef';
const OPENROUTER_KEY = 'sk-or-v1-test-router-key-0123456789abcdef';
const GEMINI_KEY = 'AIzaSyTestGeminiRouterKey0123456789';

const okJson = (content, usage = { prompt_tokens: 400, completion_tokens: 120, total_tokens: 520 }) =>
  Response.json({
    choices: [{ finish_reason: 'stop', message: { content: typeof content === 'string' ? content : JSON.stringify(content) } }],
    usage,
  });

test('normalizeProviderPayload preserves Kimi K3.1 Pro fixed top_p constraint and OpenRouter cleanliness', () => {
  assert.match(AI_PROVIDER_ROUTER_VERSION, /ai-provider-router/);
  const kimiPayload = normalizeProviderPayload(DEFAULT_KIMI_VISION_MODEL, 'nvidia', {
    messages: [{ role: 'system', content: '/no_think' }, { role: 'user', content: 'Judge look' }],
    temperature: 0.1,
    top_p: 0.9,
    max_tokens: 280,
    response_format: { type: 'json_schema', json_schema: { name: 'test', strict: true, schema: { type: 'object' } } },
  });
  assert.equal(Object.hasOwn(kimiPayload, 'top_p'), false, 'Kimi K3.1 Pro rejects explicit top_p != 0.95 with HTTP 400');
  assert.equal(kimiPayload.model, DEFAULT_KIMI_VISION_MODEL);
  assert.deepEqual(kimiPayload.response_format, { type: 'json_object' });
  assert.deepEqual(kimiPayload.chat_template_kwargs, { enable_thinking: false });
  assert.equal(kimiPayload.messages.length, 1, 'bare /no_think sentinel stripped for non-Nemotron');

  const openrouterPayload = normalizeProviderPayload(DEFAULT_OPENROUTER_VISION_MODEL, 'openrouter', {
    messages: [{ role: 'system', content: '/no_think' }, { role: 'user', content: 'Judge look' }],
    temperature: 0.2,
    top_p: 0.95,
    chat_template_kwargs: { enable_thinking: false },
  });
  assert.equal(Object.hasOwn(openrouterPayload, 'chat_template_kwargs'), false);
  assert.equal(openrouterPayload.top_p, 0.95);
  assert.equal(openrouterPayload.messages.length, 1);

  const nemotronPayload = normalizeProviderPayload(DEFAULT_NVIDIA_VISION_MODEL, 'nvidia', {
    messages: [{ role: 'system', content: '/no_think' }, { role: 'user', content: 'Judge look' }],
    top_p: 0.95,
    chat_template_kwargs: { enable_thinking: false },
  });
  assert.equal(nemotronPayload.top_p, 0.95);
  assert.equal(nemotronPayload.messages.length, 2);
});

test('multi-provider failover routes from failing NVIDIA NIM to OpenRouter Gemini 2.5 Flash with telemetry', async () => {
  const seen = [];
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    fetchImpl: async (url, init) => {
      const body = JSON.parse(init.body);
      seen.push({ url, model: body.model, auth: init.headers.Authorization, redirect: init.redirect });
      if (url === PROVIDER_ENDPOINTS.nvidia) {
        return new Response('upstream overloaded', { status: 503 });
      }
      assert.equal(url, PROVIDER_ENDPOINTS.openrouter);
      assert.equal(init.headers['X-Title'], 'AIWardrobe-Stylist6');
      return okJson({ score: 8.6, ok: true }, { prompt_tokens: 1000, completion_tokens: 200, total_tokens: 1200 });
    },
  });

  const res = await callVisionModel({
    router,
    model: DEFAULT_NVIDIA_VISION_MODEL,
    prompt: 'Evaluate this 4-item studio look board.',
    images: [{ mimeType: 'image/jpeg', data: Buffer.from('fake-jpeg').toString('base64'), label: 'Board:' }],
    parseJson: true,
    maxTransientRetries: 0,
  });

  assert.equal(res.ok, true);
  assert.equal(res.failedOver, true);
  assert.equal(res.provider, 'openrouter');
  assert.equal(res.model, DEFAULT_OPENROUTER_VISION_MODEL);
  assert.deepEqual(res.parsedJson, { score: 8.6, ok: true });
  assert.equal(res.attempts.length, 2);
  assert.equal(res.telemetry.promptTokens, 1000);
  assert.equal(res.telemetry.completionTokens, 200);
  assert.ok(res.telemetry.estimatedCostUsd > 0);
  assert.ok(seen.every((s) => s.redirect === 'error'));

  const health = getProviderHealth(router);
  assert.equal(health.providers.nvidia.totalFailures, 1);
  assert.equal(health.providers.openrouter.totalSuccesses, 1);
  assert.equal(health.totals.failovers, 1);
  assert.doesNotMatch(JSON.stringify(health), new RegExp(`${NVIDIA_KEY}|${OPENROUTER_KEY}`));
});

test('per-provider circuit breaker transitions closed -> open -> half_open -> closed', async () => {
  let now = 10_000;
  const breaker = createCircuitBreaker({ failureThreshold: 2, cooldownMs: 5000, nowFn: () => now });
  assert.equal(breaker.canExecute().allowed, true);
  breaker.recordFailure('http_503');
  assert.equal(breaker.snapshot().state, 'closed');
  breaker.recordFailure('http_503');
  assert.equal(breaker.snapshot().state, 'open');
  assert.equal(breaker.canExecute().allowed, false);
  assert.equal(breaker.snapshot().cooldownRemainingMs, 5000);

  now += 5001;
  const probe = breaker.canExecute();
  assert.equal(probe.allowed, true);
  assert.equal(probe.state, 'half_open');
  assert.equal(probe.probe, true);
  // Second concurrent probe blocked while first probe in flight
  assert.equal(breaker.canExecute().allowed, false);

  // Probe fails -> immediately reopens
  breaker.recordFailure('http_503');
  assert.equal(breaker.snapshot().state, 'open');

  // Cooldown passes again -> probe succeeds -> closed
  now += 5001;
  assert.equal(breaker.canExecute().allowed, true);
  breaker.recordSuccess();
  assert.equal(breaker.snapshot().state, 'closed');
  assert.equal(breaker.snapshot().consecutiveFailures, 0);
});

test('open circuit short-circuits failing provider with zero outbound HTTP calls', async () => {
  let nvidiaHits = 0;
  let openrouterHits = 0;
  let now = 1_000;
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    circuitFailureThreshold: 2,
    circuitCooldownMs: 20_000,
    nowFn: () => now,
    fetchImpl: async (url) => {
      if (url === PROVIDER_ENDPOINTS.nvidia) {
        nvidiaHits++;
        return new Response('down', { status: 502 });
      }
      openrouterHits++;
      return okJson({ winner: 'F01' });
    },
  });

  // Two failures trip NVIDIA breaker
  await callTextModel({ router, model: DEFAULT_NVIDIA_TEXT_MODEL, prompt: 'test 1', maxTransientRetries: 0 });
  await callTextModel({ router, model: DEFAULT_NVIDIA_TEXT_MODEL, prompt: 'test 2', maxTransientRetries: 0 });
  assert.equal(nvidiaHits, 2);
  assert.equal(router.getProviderHealth().providers.nvidia.state, 'open');

  // Third call skips NVIDIA completely without hitting fetch for NVIDIA
  const third = await callTextModel({ router, model: DEFAULT_NVIDIA_TEXT_MODEL, prompt: 'test 3', maxTransientRetries: 0 });
  assert.equal(third.ok, true);
  assert.equal(third.provider, 'openrouter');
  assert.equal(nvidiaHits, 2, 'open circuit must not dispatch HTTP to failing provider');
  assert.equal(openrouterHits, 3);
  assert.equal(third.attempts[0].error, 'circuit_open');
});

test('adaptive concurrency semaphore queues smoothly up to maxConcurrency, respects deadlines, and backs off on 429', async () => {
  const sem = createAdaptiveSemaphore({ maxConcurrency: 4, minConcurrency: 2, recoverySuccessThreshold: 2 });
  const permits = await Promise.all([sem.acquire(), sem.acquire(), sem.acquire(), sem.acquire()]);
  assert.equal(sem.stats().inFlight, 4);
  assert.equal(sem.stats().peakInFlight, 4);

  // Fifth caller queues smoothly and succeeds once a permit releases
  const queued = sem.acquire({ timeoutMs: 500 });
  assert.equal(sem.stats().queued, 1);

  // Sixth caller with tight deadline times out cleanly without leaking
  await assert.rejects(() => sem.acquire({ timeoutMs: 15 }), /queue_deadline/);
  assert.equal(sem.stats().totalQueueTimeouts, 1);
  assert.equal(sem.stats().queued, 1);

  permits[0].release();
  const fifth = await queued;
  assert.equal(sem.stats().inFlight, 4);
  fifth.release();
  permits.slice(1).forEach((p) => p.release());
  assert.equal(sem.stats().inFlight, 0);

  // AIMD backoff on 429 and gradual recovery on successes
  sem.onRateLimit();
  assert.equal(sem.stats().effectiveLimit, 2);
  sem.onSuccess();
  sem.onSuccess();
  assert.equal(sem.stats().effectiveLimit, 3);
  sem.onSuccess();
  sem.onSuccess();
  assert.equal(sem.stats().effectiveLimit, 4);
});

test('selectCrossLabModel chooses a different lab/family than the generator and respects circuit health', async () => {
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    openrouterFallbackVisionModels: ['anthropic/claude-3.5-haiku'],
    circuitFailureThreshold: 1,
    fetchImpl: async (url) => (url === PROVIDER_ENDPOINTS.openrouter
      ? new Response('limit', { status: 429 })
      : okJson({ ok: true })),
  });

  const pick1 = selectCrossLabModel('nemotron', { router, capability: 'vision' });
  assert.ok(pick1);
  assert.equal(pick1.crossLab, true);
  assert.notEqual(pick1.family, 'nemotron');
  assert.notEqual(pick1.lab, 'nvidia');
  assert.equal(pick1.model, DEFAULT_OPENROUTER_VISION_MODEL);
  assert.ok(pick1.fallbacks.some((f) => f.model === DEFAULT_KIMI_VISION_MODEL));
  assert.ok(pick1.fallbacks.some((f) => f.model === DEFAULT_GEMMA_VISION_MODEL));

  // If OpenRouter trips its circuit, cross-lab automatically promotes Kimi K3.1 Pro (Moonshot)
  await router.callVisionModel({ model: DEFAULT_OPENROUTER_VISION_MODEL, prompt: 'probe', allowFailover: false, maxTransientRetries: 0 });
  assert.equal(router.getProviderHealth().providers.openrouter.state, 'open');

  const pick2 = router.selectCrossLabModel(DEFAULT_NVIDIA_VISION_MODEL, { capability: 'vision' });
  assert.equal(pick2.model, DEFAULT_KIMI_VISION_MODEL);
  assert.equal(pick2.lab, 'moonshot');
  assert.equal(pick2.provider, 'nvidia');

  // With only NVIDIA configured, excluding nemotron still finds Kimi and Gemma
  const nvidiaOnly = createProviderRouter({ nvidiaApiKey: NVIDIA_KEY, openrouterApiKey: '' });
  const pick3 = nvidiaOnly.selectCrossLabModel('nvidia/nemotron-3.5-super-vl-120b-a12b', { capability: 'vision' });
  assert.equal(pick3.model, DEFAULT_KIMI_VISION_MODEL);
  assert.ok(pick3.fallbacks.some((f) => f.model === DEFAULT_GEMMA_VISION_MODEL));

  // With allowSameLabFallback: true, cross-lab models stay first and same-lab Nemotron is appended at tail
  const pickWithTail = nvidiaOnly.selectCrossLabModel(DEFAULT_NVIDIA_VISION_MODEL, { capability: 'vision', allowSameLabFallback: true });
  assert.equal(pickWithTail.model, DEFAULT_KIMI_VISION_MODEL);
  assert.equal(pickWithTail.fallbacks[pickWithTail.fallbacks.length - 1]?.model, DEFAULT_NVIDIA_VISION_MODEL);
});

test('router rejects oversized response bodies and honors abort signal cleanly', async () => {
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    fetchImpl: async () => new Response('x'.repeat(20_000), { status: 200 }),
  });
  const oversized = await router.callTextModel({
    model: DEFAULT_NVIDIA_TEXT_MODEL,
    prompt: 'hello',
    maxResponseBytes: 4096,
    allowFailover: false,
  });
  assert.equal(oversized.ok, false);
  assert.equal(oversized.error, 'provider_body_too_large');

  const controller = new AbortController();
  controller.abort();
  const aborted = await router.callTextModel({
    model: DEFAULT_NVIDIA_TEXT_MODEL,
    prompt: 'hello',
    signal: controller.signal,
    allowFailover: false,
  });
  assert.equal(aborted.ok, false);
  assert.equal(aborted.error, 'aborted');
  resetDefaultProviderRouter();
});

test('preferCrossLabFastVision routes primary vision to OpenRouter Gemini 2.5 Flash and fails over cleanly to NVIDIA VL / Gemma with circuit breaker', async () => {
  const seen = [];
  let openrouterDown = false;
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    circuitFailureThreshold: 2,
    fetchImpl: async (url, init) => {
      const body = JSON.parse(init.body);
      seen.push({ url, model: body.model });
      if (url === PROVIDER_ENDPOINTS.openrouter) {
        if (openrouterDown) return new Response('overloaded', { status: 503 });
        return okJson({ verdict: 'fast_openrouter_ok' });
      }
      assert.equal(url, PROVIDER_ENDPOINTS.nvidia);
      return okJson({ verdict: 'nvidia_failover_ok', model: body.model });
    },
  });

  // 1. Healthy OpenRouter -> Gemini 2.5 Flash wins immediately as primary
  const fast = await router.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    preferCrossLabFastVision: true,
    prompt: 'Inspect 1024x1024 studio board',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(fast.ok, true);
  assert.equal(fast.provider, 'openrouter');
  assert.equal(fast.model, DEFAULT_OPENROUTER_VISION_MODEL);
  assert.equal(fast.failedOver, false);

  // 2. OpenRouter fails -> automatic failover to NVIDIA 120B VL; 2 failures trip OpenRouter circuit
  openrouterDown = true;
  const fo1 = await router.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    preferCrossLabFastVision: true,
    prompt: 'Inspect board 2',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(fo1.ok, true);
  assert.equal(fo1.failedOver, true);
  assert.equal(fo1.provider, 'nvidia');
  assert.equal(fo1.model, DEFAULT_NVIDIA_VISION_MODEL);

  const fo2 = await router.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    preferCrossLabFastVision: true,
    prompt: 'Inspect board 3',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(fo2.ok, true);
  assert.equal(router.getProviderHealth().providers.openrouter.state, 'open');

  // 3. With OpenRouter circuit open, third call skips OpenRouter HTTP completely (0ms short-circuit!)
  const openrouterCallsBefore = seen.filter((s) => s.url === PROVIDER_ENDPOINTS.openrouter).length;
  const fo3 = await router.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    preferCrossLabFastVision: true,
    prompt: 'Inspect board 4',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(fo3.ok, true);
  assert.equal(fo3.provider, 'nvidia');
  assert.equal(fo3.attempts[0].error, 'circuit_open');
  assert.equal(
    seen.filter((s) => s.url === PROVIDER_ENDPOINTS.openrouter).length,
    openrouterCallsBefore,
    'open circuit must not hit OpenRouter HTTP endpoint',
  );
});

test('per-model fast-probe timeout cools down Kimi without tripping NVIDIA breaker, and getSharedProviderRouter isolates overrides', async () => {
  let now = 100_000;
  const seenModels = [];
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    nowFn: () => now,
    circuitFailureThreshold: 2,
    modelCooldownMs: 60_000,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      seenModels.push(body.model);
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      }
      return okJson({ score: 8.6, model: body.model });
    },
  });

  // 1. First call probes Kimi with primaryTimeoutMs (< Kimi defaultTimeoutMs 14_000), fails over cleanly to Nemotron
  const first = await router.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    prompt: 'Inspect portfolio',
    primaryTimeoutMs: 40,
    providerTimeoutMs: 500,
    timeoutMs: 1_500,
    maxTransientRetries: 0,
    parseJson: true,
  });
  assert.equal(first.ok, true);
  assert.equal(first.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.equal(router.getProviderHealth().providers.nvidia.state, 'closed', 'fast-probe timeout must not trip provider breaker');

  // 2. Second call immediately skips cooled-down Kimi and goes straight to Nemotron with zero Kimi stall
  seenModels.length = 0;
  const second = await router.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    prompt: 'Inspect portfolio again',
    primaryTimeoutMs: 40,
    providerTimeoutMs: 500,
    timeoutMs: 1_500,
    maxTransientRetries: 0,
    parseJson: true,
  });
  assert.equal(second.ok, true);
  assert.deepEqual(seenModels, [DEFAULT_NVIDIA_VISION_MODEL], 'cooled-down Kimi must move behind healthy Nemotron');

  // 3. getSharedProviderRouter reuses per-key instances without overrides, and isolates custom fetchImpl instances
  resetDefaultProviderRouter();
  const sharedA = getSharedProviderRouter({ nvidiaApiKey: NVIDIA_KEY, openrouterApiKey: '' });
  const sharedB = getSharedProviderRouter({ nvidiaApiKey: NVIDIA_KEY, openrouterApiKey: '' });
  const isolated = getSharedProviderRouter({ nvidiaApiKey: NVIDIA_KEY, openrouterApiKey: '', fetchImpl: async () => okJson({ ok: true }) });
  assert.equal(sharedA, sharedB);
  assert.notEqual(sharedA, isolated);
  resetDefaultProviderRouter();
});

test('direct Google Gemini OpenAI-compatible provider routes fast vision, strips NVIDIA-only kwargs, and keys shared router cache', async () => {
  assert.equal(PROVIDER_ENDPOINTS.gemini, 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions');
  assert.equal(DEFAULT_GEMINI_VISION_MODEL, 'gemini-2.5-flash');
  const spec = resolveModelSpec('gemini-2.5-flash');
  assert.equal(spec.provider, 'gemini');
  assert.equal(spec.family, 'gemini');
  assert.equal(spec.lab, 'google');
  assert.equal(spec.supportsVision, true);
  assert.equal(spec.supportsText, true);
  assert.equal(spec.supportsJsonSchema, true);
  assert.equal(spec.defaultTimeoutMs, 10_000);
  assert.equal(spec.crossLabRank, 8);

  const geminiPayload = normalizeProviderPayload('gemini-2.5-flash', 'gemini', {
    messages: [{ role: 'system', content: '/no_think' }, { role: 'user', content: 'Compose outfits' }],
    chat_template_kwargs: { enable_thinking: false },
    response_format: { type: 'json_schema', json_schema: { name: 'outfits', strict: true, schema: { type: 'object' } } },
  });
  assert.equal(Object.hasOwn(geminiPayload, 'chat_template_kwargs'), false);
  assert.equal(geminiPayload.messages.length, 1);
  assert.equal(geminiPayload.response_format.type, 'json_schema');

  const seen = [];
  const router = createProviderRouter({
    env: { GEMINI_API_KEY: GEMINI_KEY },
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    fetchImpl: async (url, init) => {
      const body = JSON.parse(init.body);
      seen.push({ url, model: body.model, auth: init.headers.Authorization });
      return okJson({ ok: true });
    },
  });
  assert.equal(router.isProviderConfigured('gemini'), true);

  const res = await router.callVisionModel({
    preferCrossLabFastVision: true,
    prompt: 'Inspect showroom',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(res.ok, true);
  assert.equal(res.provider, 'gemini');
  assert.equal(res.model, 'gemini-2.5-flash');
  assert.equal(seen[0].url, PROVIDER_ENDPOINTS.gemini);
  assert.equal(seen[0].auth, `Bearer ${GEMINI_KEY}`);

  // getSharedProviderRouter separates cache entries by geminiApiKey
  resetDefaultProviderRouter();
  const s1 = getSharedProviderRouter({ nvidiaApiKey: NVIDIA_KEY, geminiApiKey: GEMINI_KEY });
  const s2 = getSharedProviderRouter({ nvidiaApiKey: NVIDIA_KEY, geminiApiKey: GEMINI_KEY });
  const s3 = getSharedProviderRouter({ nvidiaApiKey: NVIDIA_KEY, geminiApiKey: 'AIzaSyDifferentGeminiKey0123456789' });
  assert.equal(s1, s2);
  assert.notEqual(s1, s3);
  resetDefaultProviderRouter();
});

test('HTTP 404/410 cools down retired model for 30m and HTTP 401/402/403 trips breaker for 5m without altering 503 cooldown', async () => {
  let now = 50_000;
  const gemmaAndNemotronSeen = [];
  const router410 = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    nowFn: () => now,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      gemmaAndNemotronSeen.push(body.model);
      if (body.model === DEFAULT_GEMMA_VISION_MODEL) {
        return new Response('model retired', { status: 410 });
      }
      return okJson({ ok: true, model: body.model });
    },
  });

  // First call hits retired Gemma 4 (410) and fails over to Nemotron without tripping NVIDIA breaker
  const first = await router410.callVisionModel({
    model: DEFAULT_GEMMA_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    prompt: 'Inspect look',
    allowFailover: false,
    maxTransientRetries: 0,
  });
  assert.equal(first.ok, true);
  assert.equal(first.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.equal(router410.getProviderHealth().providers.nvidia.state, 'closed');

  // Within 30 minutes, Gemma 4 is skipped completely (0 HTTP requests to Gemma)
  gemmaAndNemotronSeen.length = 0;
  now += 15 * 60_000;
  const second = await router410.callVisionModel({
    model: DEFAULT_GEMMA_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    prompt: 'Inspect look 2',
    allowFailover: false,
    maxTransientRetries: 0,
  });
  assert.equal(second.ok, true);
  assert.deepEqual(gemmaAndNemotronSeen, [DEFAULT_NVIDIA_VISION_MODEL]);

  // After 30 minutes elapse, Gemma 4 cooldown expires
  gemmaAndNemotronSeen.length = 0;
  now += 15 * 60_000 + 1;
  await router410.callVisionModel({
    model: DEFAULT_GEMMA_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    prompt: 'Inspect look 3',
    allowFailover: false,
    maxTransientRetries: 0,
  });
  assert.equal(gemmaAndNemotronSeen[0], DEFAULT_GEMMA_VISION_MODEL);

  // HTTP 402 trips OpenRouter breaker immediately with 5-minute cooldown, while 503 uses default 30s cooldown
  let nowBreaker = 100_000;
  const routerBilling = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    nowFn: () => nowBreaker,
    circuitFailureThreshold: 2,
    circuitCooldownMs: 30_000,
    fetchImpl: async (url) => (
      url === PROVIDER_ENDPOINTS.openrouter
        ? new Response('out of credits', { status: 402 })
        : new Response('overloaded', { status: 503 })
    ),
  });
  await routerBilling.callVisionModel({
    model: DEFAULT_OPENROUTER_VISION_MODEL,
    provider: 'openrouter',
    allowFailover: false,
    maxTransientRetries: 0,
  });
  const orSnap = routerBilling.getProviderHealth().providers.openrouter;
  assert.equal(orSnap.state, 'open');
  assert.equal(orSnap.cooldownRemainingMs, 5 * 60_000);

  await routerBilling.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    maxTransientRetries: 0,
  });
  await routerBilling.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    maxTransientRetries: 0,
  });
  const nvSnap = routerBilling.getProviderHealth().providers.nvidia;
  assert.equal(nvSnap.state, 'open');
  assert.equal(nvSnap.cooldownRemainingMs, 30_000);
});

test('opt-in hedged failover races chain[1] after hedgeDelayMs, aborts loser, cools slow chain[0], and falls back through chain[2..]', async () => {
  // 1. chain[0] stalls past hedgeDelayMs -> chain[1] wins in parallel, aborts chain[0], cools down chain[0]
  const seen1 = [];
  let abortedChain0 = false;
  const router1 = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    modelCooldownMs: 60_000,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      seen1.push(body.model);
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => {
            abortedChain0 = true;
            reject(new Error('aborted'));
          }, { once: true });
        });
      }
      return okJson({ winner: body.model });
    },
  });

  const hedgedWin = await router1.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 25,
    prompt: 'Hedge test',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(hedgedWin.ok, true);
  assert.equal(hedgedWin.failedOver, true);
  assert.equal(hedgedWin.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.equal(abortedChain0, true);
  assert.equal(router1.semaphore.stats().inFlight, 0);

  // Subsequent call skips cooled-down Kimi immediately
  seen1.length = 0;
  const postCooldown = await router1.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 25,
    prompt: 'Hedge test 2',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(postCooldown.ok, true);
  assert.deepEqual(seen1, [DEFAULT_NVIDIA_VISION_MODEL]);

  // 2. chain[0] finishes before hedgeDelayMs -> chain[1] never launched
  const seen2 = [];
  const router2 = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      seen2.push(body.model);
      return okJson({ fast: true });
    },
  });
  const fastPrimary = await router2.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 200,
    prompt: 'Fast primary test',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(fastPrimary.ok, true);
  assert.equal(fastPrimary.failedOver, false);
  assert.deepEqual(seen2, [DEFAULT_KIMI_VISION_MODEL]);

  // 3. Both chain[0] and chain[1] fail -> sequential continuation through chain[2..]
  const seen3 = [];
  const router3 = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      seen3.push(body.model);
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        await new Promise((r) => setTimeout(r, 35));
        return new Response('kimi err', { status: 503 });
      }
      if (body.model === DEFAULT_GEMMA_VISION_MODEL) {
        return new Response('gemma retired', { status: 410 });
      }
      return okJson({ rescuedBy: body.model });
    },
  });
  const tailWin = await router3.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [
      { model: DEFAULT_GEMMA_VISION_MODEL, provider: 'nvidia' },
      { model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' },
    ],
    allowFailover: false,
    hedgeDelayMs: 15,
    prompt: 'Chain tail test',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(tailWin.ok, true);
  assert.equal(tailWin.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.equal(tailWin.failedOver, true);
  assert.deepEqual(seen3, [DEFAULT_KIMI_VISION_MODEL, DEFAULT_GEMMA_VISION_MODEL, DEFAULT_NVIDIA_VISION_MODEL]);
});

test('router omits 410 unavailable models, deprioritizes open breakers ahead of hedged legs, and caps cooled fallback timeout to 4s', async () => {
  // 1. 410 model_unavailable is omitted when healthy targets exist; open circuit is moved behind healthy targets
  const dispatchedModels = [];
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    circuitFailureThreshold: 1,
    circuitCooldownMs: 60_000,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      dispatchedModels.push(body.model);
      if (body.model === DEFAULT_OPENROUTER_VISION_MODEL) {
        return new Response('payment required', { status: 402 });
      }
      if (body.model === DEFAULT_GEMMA_VISION_MODEL) {
        return new Response('retired', { status: 410 });
      }
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        await new Promise((r) => setTimeout(r, 40));
        return okJson({ slowKimi: true });
      }
      return okJson({ fastNemotron: true });
    },
  });

  // Warm up failures: OpenRouter trips breaker (402), Gemma gets 410 model_unavailable
  const seed = await router.callVisionModel({
    model: DEFAULT_OPENROUTER_VISION_MODEL,
    provider: 'openrouter',
    fallbacks: [
      { model: DEFAULT_GEMMA_VISION_MODEL, provider: 'nvidia' },
      { model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' },
    ],
    allowFailover: false,
    prompt: 'Seed failures',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(seed.ok, true);
  assert.equal(seed.model, DEFAULT_NVIDIA_VISION_MODEL);

  // Subsequent hedged call requesting OpenRouter -> Gemma -> Kimi -> Nemotron should put [Kimi, Nemotron] as the two hedged legs (skipping Gemma 410 and deprioritizing OpenRouter open breaker)
  dispatchedModels.length = 0;
  const hedged = await router.callVisionModel({
    model: DEFAULT_OPENROUTER_VISION_MODEL,
    provider: 'openrouter',
    fallbacks: [
      { model: DEFAULT_GEMMA_VISION_MODEL, provider: 'nvidia' },
      { model: DEFAULT_KIMI_VISION_MODEL, provider: 'nvidia' },
      { model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' },
    ],
    allowFailover: false,
    hedgeDelayMs: 10,
    prompt: 'Post-cooldown hedge order',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(hedged.ok, true);
  assert.equal(hedged.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.ok(!dispatchedModels.includes(DEFAULT_GEMMA_VISION_MODEL), '410 model_unavailable must be omitted while healthy targets exist');
  assert.ok(!dispatchedModels.includes(DEFAULT_OPENROUTER_VISION_MODEL), 'open breaker must be deprioritized behind healthy hedged legs');
  assert.deepEqual(dispatchedModels, [DEFAULT_KIMI_VISION_MODEL, DEFAULT_NVIDIA_VISION_MODEL]);

  // 2. Timeout-cooled fallback target (idx > 0) uses capped <=4s timeout even if caller passed providerTimeoutMs=16s
  let observedFallbackElapsedMs = 0;
  const timeoutRouter = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    modelCooldownMs: 60_000,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        // Never resolves unless aborted by router signal
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          }, { once: true });
        });
      }
      if (body.model === DEFAULT_OPENROUTER_VISION_MODEL) {
        return new Response('down', { status: 503 });
      }
      return okJson({ recovered: true });
    },
  });

  // First put Kimi into timeout cooldown via fast primary probe
  await timeoutRouter.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    primaryTimeoutMs: 60,
    timeoutMs: 500,
    prompt: 'Put Kimi on timeout cooldown',
    parseJson: true,
    maxTransientRetries: 0,
  });

  // Now call OpenRouter (503) -> Kimi (idx=1, timeout-cooled) -> Nemotron (idx=2)
  // Using real 4s cap would take ~4s; let's assert via aborted signal timing check or simulated clock? We can use nowFn? No, AbortController uses real setTimeout.
  // Verify idx=1 Kimi does not burn 16s: test with a short total timeoutMs and verify Kimi fails fast within <=4.3s!
  const t0 = Date.now();
  const cappedRes = await timeoutRouter.callVisionModel({
    model: DEFAULT_OPENROUTER_VISION_MODEL,
    provider: 'openrouter',
    fallbacks: [
      { model: DEFAULT_KIMI_VISION_MODEL, provider: 'nvidia' },
      { model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' },
    ],
    allowFailover: false,
    timeoutMs: 12_000,
    providerTimeoutMs: 10_000,
    prompt: 'Verify 4s cap on cooled fallback',
    parseJson: true,
    maxTransientRetries: 0,
  });
  observedFallbackElapsedMs = Date.now() - t0;
  assert.equal(cappedRes.ok, true);
  assert.equal(cappedRes.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.ok(observedFallbackElapsedMs < 5_500, `cooled fallback should be capped near 4s, not 10s (took ${observedFallbackElapsedMs}ms)`);
});

test('sameTargetHedgeDelayMs rescues single-worker stalls without wasting cross-hedges on cooled targets or tripping breaker', async () => {
  // 1. Healthy Nemotron + cooled Kimi must NOT launch a wasteful Kimi cross-hedge at hedgeDelayMs;
  //    instead, when Nemotron leg0 stalls past sameTargetHedgeDelayMs, leg1 on Nemotron rescues it!
  const dispatched = [];
  let nemotronAttempt = 0;
  let leg0Aborted = false;
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    modelCooldownMs: 60_000,
    circuitFailureThreshold: 2,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      dispatched.push(body.model);
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      }
      nemotronAttempt += 1;
      if (nemotronAttempt === 1) {
        return okJson({ seeded: true });
      }
      if (nemotronAttempt === 2) {
        // Stall leg0 on second call to simulate a hung NIM serverless GPU worker
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => {
            leg0Aborted = true;
            reject(new Error('aborted'));
          }, { once: true });
        });
      }
      return okJson({ rescuedByLeg1: true, attempt: nemotronAttempt });
    },
  });

  // Cool down Kimi via hedged call where Nemotron wins
  const seed = await router.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 15,
    prompt: 'Cool down Kimi',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(seed.ok, true);
  assert.equal(seed.model, DEFAULT_NVIDIA_VISION_MODEL);

  // Now chain reorders to [Nemotron (healthy), Kimi (cooled)].
  // hedgeDelayMs=10 must NOT cross-hedge Kimi; sameTargetHedgeDelayMs=30 rescues stalled Nemotron leg0!
  dispatched.length = 0;
  const rescued = await router.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 10,
    sameTargetHedgeDelayMs: 30,
    timeoutMs: 2_000,
    providerTimeoutMs: 1_500,
    prompt: 'Rescue stalled NIM worker',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(rescued.ok, true);
  assert.equal(rescued.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.equal(rescued.failedOver, false);
  assert.equal(rescued.parsedJson?.rescuedByLeg1, true);
  assert.equal(leg0Aborted, true, 'stalled leg0 must be aborted cleanly once leg1 wins');
  assert.deepEqual(dispatched, [DEFAULT_NVIDIA_VISION_MODEL, DEFAULT_NVIDIA_VISION_MODEL], 'must never launch wasteful cooled Kimi cross-hedge');
  assert.equal(router.semaphore.stats().inFlight, 0, 'all semaphore permits must be released');
  assert.equal(router.getProviderHealth().providers.nvidia.state, 'closed', 'same-target straggler rescue must not trip breaker');

  // 2. Fast primary response (< sameTargetHedgeDelayMs) sends exactly 1 request (zero extra calls)
  dispatched.length = 0;
  const fast = await router.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    sameTargetHedgeDelayMs: 500,
    timeoutMs: 2_000,
    prompt: 'Fast normal call',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(fast.ok, true);
  assert.deepEqual(dispatched, [DEFAULT_NVIDIA_VISION_MODEL]);

  // 3. Non-transient HTTP 402 fails over immediately to chain[1] without duplicating chain[0]
  const seen402 = [];
  const router402 = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: OPENROUTER_KEY,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      seen402.push(body.model);
      if (body.model === DEFAULT_OPENROUTER_VISION_MODEL) {
        return new Response('payment required', { status: 402 });
      }
      return okJson({ fallbackOk: true });
    },
  });
  const res402 = await router402.callVisionModel({
    model: DEFAULT_OPENROUTER_VISION_MODEL,
    provider: 'openrouter',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    sameTargetHedgeDelayMs: 50,
    timeoutMs: 2_000,
    prompt: 'Non-transient 402 failover',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(res402.ok, true);
  assert.equal(res402.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.deepEqual(seen402, [DEFAULT_OPENROUTER_VISION_MODEL, DEFAULT_NVIDIA_VISION_MODEL]);

  // 4. When both leg0 and speculative leg1 time out, provider circuit breaker counts only 1 logical failure (not 2)
  const doubleFailRouter = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    circuitFailureThreshold: 2,
    fetchImpl: async (_url, init) => new Promise((_resolve, reject) => {
      init.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
    }),
  });
  const bothTimedOut = await doubleFailRouter.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    sameTargetHedgeDelayMs: 25,
    providerTimeoutMs: 70,
    timeoutMs: 260,
    prompt: 'Both legs timeout',
    maxTransientRetries: 0,
  });
  assert.equal(bothTimedOut.ok, false);
  assert.equal(doubleFailRouter.getProviderHealth().providers.nvidia.state, 'closed', 'speculative duplicate timeout must not double-trip breaker');
  assert.equal(doubleFailRouter.getProviderHealth().providers.nvidia.consecutiveFailures, 1);
  assert.equal(doubleFailRouter.semaphore.stats().inFlight, 0);
});

test('speculative hedging enforces 429 single-strike backoff, suppresses storms under saturation, and rescues cross-hedge leg1 stalls cleanly', async () => {
  // 1. Both leg0 and speculative leg1 hitting 429 record only 1 breaker failure and 1 semaphore backoff
  let calls429 = 0;
  const router429 = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    circuitFailureThreshold: 2,
    maxConcurrency: 10,
    fetchImpl: async () => {
      calls429 += 1;
      await new Promise((r) => setTimeout(r, calls429 === 1 ? 55 : 10));
      return new Response(JSON.stringify({ error: 'rate_limit' }), {
        status: 429,
        headers: { 'content-type': 'application/json' },
      });
    },
  });
  const res429 = await router429.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    sameTargetHedgeDelayMs: 20,
    timeoutMs: 1_500,
    prompt: '429 single-strike test',
    maxTransientRetries: 0,
  });
  assert.equal(res429.ok, false);
  assert.equal(calls429, 2);
  assert.equal(router429.getProviderHealth().providers.nvidia.state, 'closed');
  assert.equal(router429.getProviderHealth().providers.nvidia.consecutiveFailures, 1);
  assert.equal(router429.semaphore.stats().effectiveLimit, 7, 'AIMD backoff must apply once per logical call, not twice');

  // 2. Saturated semaphore suppresses speculative duplicates so congestion never triggers a hedge storm
  let dispatched = 0;
  const releases = [];
  const satRouter = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    maxConcurrency: 2,
    fetchImpl: async () => {
      dispatched += 1;
      return new Promise((resolve) => {
        releases.push(() => resolve(okJson({ ok: true })));
      });
    },
  });
  const pA = satRouter.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    sameTargetHedgeDelayMs: 25,
    timeoutMs: 2_000,
    prompt: 'Saturated A',
    parseJson: true,
    maxTransientRetries: 0,
  });
  const pB = satRouter.callVisionModel({
    model: DEFAULT_NVIDIA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    sameTargetHedgeDelayMs: 25,
    timeoutMs: 2_000,
    prompt: 'Saturated B',
    parseJson: true,
    maxTransientRetries: 0,
  });
  await new Promise((r) => setTimeout(r, 60));
  assert.equal(dispatched, 2);
  assert.equal(satRouter.semaphore.stats().queued, 0, 'speculative duplicates must not pile onto saturated semaphore');
  while (releases.length) releases.shift()();
  const [rA, rB] = await Promise.all([pA, pB]);
  assert.equal(rA.ok, true);
  assert.equal(rB.ok, true);
  assert.equal(satRouter.semaphore.stats().inFlight, 0);

  // 3. Cross-hedge leg1b rescues stalled chain[1] (e.g. cold Act 2 Nemotron stall) without tripping breaker
  let nemotronHits = 0;
  const crossRescueRouter = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    circuitFailureThreshold: 2,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      }
      nemotronHits += 1;
      if (nemotronHits === 1) {
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      }
      return okJson({ rescuedLeg1b: true });
    },
  });
  const rescuedCross = await crossRescueRouter.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 15,
    primaryTimeoutMs: 400,
    sameTargetHedgeDelayMs: 30,
    providerTimeoutMs: 1_200,
    timeoutMs: 2_500,
    prompt: 'Cross-hedge leg1b rescue',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(rescuedCross.ok, true);
  assert.equal(rescuedCross.parsedJson?.rescuedLeg1b, true);
  assert.equal(crossRescueRouter.semaphore.stats().inFlight, 0);
  assert.equal(crossRescueRouter.getProviderHealth().providers.nvidia.state, 'closed');

  // 4. Cross-hedge double timeout records only 1 failure for chain[1] (no accidental cooldown/breaker double-strike)
  const crossTimeoutRouter = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    modelCooldownMs: 60_000,
    circuitFailureThreshold: 3,
    fetchImpl: async (_url, init) => new Promise((_resolve, reject) => {
      init.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
    }),
  });
  const timedOutCross = await crossTimeoutRouter.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 15,
    primaryTimeoutMs: 40,
    sameTargetHedgeDelayMs: 30,
    providerTimeoutMs: 80,
    timeoutMs: 3_000,
    prompt: 'Cross-hedge timeout single-strike',
    maxTransientRetries: 0,
  });
  assert.equal(timedOutCross.ok, false);
  assert.equal(crossTimeoutRouter.getProviderHealth().providers.nvidia.consecutiveFailures, 1);
  assert.equal(crossTimeoutRouter.semaphore.stats().inFlight, 0);
});

test('preferFastJsonObject downgrades strict json_schema to json_object only on nvidia without altering OpenRouter, Gemini, or default behavior', () => {
  const schemaFormat = {
    type: 'json_schema',
    json_schema: {
      name: 'fast_json_test',
      strict: true,
      schema: { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'], additionalProperties: false },
    },
  };
  const payload = {
    messages: [{ role: 'user', content: 'hi' }],
    response_format: schemaFormat,
  };

  const defaultNv = normalizeProviderPayload(DEFAULT_NVIDIA_VISION_MODEL, 'nvidia', payload);
  assert.equal(defaultNv.response_format.type, 'json_schema', 'default Nemotron path keeps strict json_schema');

  const fastNv = normalizeProviderPayload(DEFAULT_NVIDIA_VISION_MODEL, 'nvidia', payload, { preferFastJsonObject: true });
  assert.equal(fastNv.response_format.type, 'json_object', 'opt-in fast JSON mode avoids NVIDIA XGrammar FSM compilation tax');

  const fastOpenRouter = normalizeProviderPayload(DEFAULT_OPENROUTER_VISION_MODEL, 'openrouter', payload, { preferFastJsonObject: true });
  assert.equal(fastOpenRouter.response_format.type, 'json_schema', 'OpenRouter Gemini preserves json_schema even with preferFastJsonObject');

  const fastGemini = normalizeProviderPayload(DEFAULT_GEMINI_VISION_MODEL, 'gemini', payload, { preferFastJsonObject: true });
  assert.equal(fastGemini.response_format.type, 'json_schema', 'direct Gemini preserves json_schema even with preferFastJsonObject');
});

test('primaryTimeoutMs only caps the caller-requested primary model and never truncates or cools down a promoted fallback', async () => {
  const seen = [];
  let nemotronCalls = 0;
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    modelCooldownMs: 60_000,
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      seen.push(body.model);
      if (body.model === DEFAULT_KIMI_VISION_MODEL) {
        return new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      }
      nemotronCalls += 1;
      if (nemotronCalls === 1) {
        return okJson({ warmed: true });
      }
      // Second Nemotron call takes 120ms (> primaryTimeoutMs=45ms, < providerTimeoutMs=800ms)
      await new Promise((resolve, reject) => {
        const t = setTimeout(resolve, 120);
        init.signal?.addEventListener('abort', () => {
          clearTimeout(t);
          reject(new Error('aborted'));
        }, { once: true });
      });
      return okJson({ promotedSurvived: true });
    },
  });

  // 1. Cool down Kimi via hedged Act 2 race where Nemotron wins
  const seed = await router.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 15,
    primaryTimeoutMs: 45,
    providerTimeoutMs: 800,
    timeoutMs: 2_000,
    prompt: 'Cool down Kimi',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(seed.ok, true);
  assert.equal(seed.model, DEFAULT_NVIDIA_VISION_MODEL);

  // 2. Next call still passes model=Kimi + primaryTimeoutMs=45, but buildAttemptChain promotes Nemotron to chain[0].
  //    Nemotron (taking 120ms) MUST NOT inherit Kimi's 45ms primaryTimeoutMs!
  seen.length = 0;
  const promoted = await router.callVisionModel({
    model: DEFAULT_KIMI_VISION_MODEL,
    provider: 'nvidia',
    fallbacks: [{ model: DEFAULT_NVIDIA_VISION_MODEL, provider: 'nvidia' }],
    allowFailover: false,
    hedgeDelayMs: 15,
    primaryTimeoutMs: 45,
    providerTimeoutMs: 800,
    timeoutMs: 2_000,
    prompt: 'Promoted Nemotron must use full providerTimeoutMs',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(promoted.ok, true, 'promoted Nemotron must not be prematurely aborted by Kimi primaryTimeoutMs');
  assert.equal(promoted.model, DEFAULT_NVIDIA_VISION_MODEL);
  assert.equal(promoted.parsedJson?.promotedSurvived, true);
  assert.deepEqual(seen, [DEFAULT_NVIDIA_VISION_MODEL]);
  assert.equal(router.getProviderHealth().providers.nvidia.state, 'closed');
});

test('selectCrossLabModel skips 410-retired models for subsequent cross-lab calls', async () => {
  const router = createProviderRouter({
    nvidiaApiKey: NVIDIA_KEY,
    openrouterApiKey: '',
    fetchImpl: async (_url, init) => {
      const body = JSON.parse(init.body);
      if (body.model === DEFAULT_GEMMA_VISION_MODEL) {
        return new Response('gemma retired', { status: 410 });
      }
      return okJson({ ok: true });
    },
  });

  const probe = await router.callVisionModel({
    model: DEFAULT_GEMMA_VISION_MODEL,
    provider: 'nvidia',
    allowFailover: false,
    prompt: 'probe 410',
    parseJson: true,
    maxTransientRetries: 0,
  });
  assert.equal(probe.ok, false);
  assert.equal(probe.httpStatus, 410);

  const pick = router.selectCrossLabModel(DEFAULT_NVIDIA_VISION_MODEL, {
    capability: 'vision',
    allowSameLabFallback: true,
  });
  assert.ok(pick);
  assert.equal(pick.model, DEFAULT_KIMI_VISION_MODEL);
  assert.equal(
    pick.fallbacks.some((f) => f.model === DEFAULT_GEMMA_VISION_MODEL),
    false,
    '410-retired Gemma must be excluded from selectCrossLabModel fallbacks while active candidates remain',
  );
});
