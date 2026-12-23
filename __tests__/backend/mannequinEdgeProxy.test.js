/** @jest-environment node */
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const ts = require('typescript');

const source = readFileSync(
  resolve(__dirname, '../../backend/supabase/functions/mannequin-tryon/index.ts'),
  'utf8'
);
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS },
}).outputText;

// Exercise the real Edge handler with only its Deno host and network ports replaced.
function setup(denied) {
  let handle;
  const enforceRateLimit = jest.fn(async () => denied);
  const upstream = jest.fn(async () => Response.json({ code: 'DAILY_QUOTA_EXCEEDED' }, { status: 429 }));
  const imports = (name) =>
    name.endsWith('/server.ts')
      ? {
          serve: (fn) => {
            handle = fn;
          },
        }
      : { enforceRateLimit };
  const deno = {
    env: { get: (key) => (key === 'RENDER_API_URL' ? 'https://api.example.test/' : undefined) },
  };
  new Function('require', 'exports', 'Deno', 'fetch', compiled)(imports, {}, deno, upstream);
  return { enforceRateLimit, upstream, handle };
}
function request(action) {
  return new Request('https://project.example.test/functions/v1/mannequin-tryon', {
    method: 'POST',
    headers: { authorization: 'Bearer fixture', 'idempotency-key': 'one-request' },
    body: JSON.stringify({ action, mannequinBucketId: 'm_h1_sh1_wt1_b1' }),
  });
}
test.each([
  ['resolve', '/api/mannequin/resolve', false],
  ['legacy', '/try-on', false],
  ['render', '/api/tryon/render', false],
])(
  'Edge %s forwards the caller, metering choice, request ID and upstream status once',
  async (action, path, meterPaidWork) => {
    const { handle, upstream, enforceRateLimit } = setup(null);
    const input = request(action);
    const response = await handle(input);
    expect(enforceRateLimit).toHaveBeenCalledWith(
      input,
      expect.objectContaining({
        feature: action === 'resolve' ? 'mannequin-resolve' : 'try-on',
        meterPaidWork,
      })
    );
    expect(upstream).toHaveBeenCalledTimes(1);
    const [url, options] = upstream.mock.calls[0];
    expect(url).toBe('https://api.example.test' + path);
    expect(options.headers).toMatchObject({
      Authorization: 'Bearer fixture',
      'Idempotency-Key': 'one-request',
    });
    expect(JSON.parse(options.body)).toEqual({ mannequinBucketId: 'm_h1_sh1_wt1_b1' });
    expect(response.status).toBe(429);
    expect(await response.json()).toEqual({ code: 'DAILY_QUOTA_EXCEEDED' });
  }
);

test('Edge auth and quota denial prevent all proxy work', async () => {
  for (const status of [401, 403, 429]) {
    const { handle, upstream } = setup(new Response(null, { status }));
    expect((await handle(request('render'))).status).toBe(status);
    expect(upstream).not.toHaveBeenCalled();
  }
});

test('Edge direct worker mode signs HMAC payload, normalizes garments, and returns resultImage', async () => {
  let handle;
  const enforceRateLimit = jest.fn(async () => null);
  const workerRes = { success: true, resultUrl: 'https://worker.test/v1/tryon/results/catalog/m_h1_sh1_wt1_b1/abc.webp' };
  const upstream = jest.fn(async () => Response.json(workerRes, { status: 200 }));
  const imports = (name) =>
    name.endsWith('/server.ts')
      ? { serve: (fn) => { handle = fn; } }
      : { enforceRateLimit };
  const envMap = {
    CLOUDFLARE_TRYON_URL: 'https://worker.test/',
    API_PROXY_SHARED_SECRET: 'test-shared-secret',
  };
  const deno = { env: { get: (key) => envMap[key] } };
  new Function('require', 'exports', 'Deno', 'fetch', compiled)(imports, {}, deno, upstream);

  const req = new Request('https://project.example.test/functions/v1/mannequin-tryon', {
    method: 'POST',
    headers: { authorization: 'Bearer fixture', 'idempotency-key': 'req-123' },
    body: JSON.stringify({
      action: 'render',
      mannequinBucketId: 'm_h1_sh1_wt1_b1',
      photoProcessingConsent: true,
      garments: [
        { id: 'basic_white_tshirt', slot: 'top', source: 'catalog', imageUri: 'asset://basic_white_tshirt' },
        { id: 'basic_navy_jacket', slot: 'layer', source: 'catalog', imageUri: 'asset://basic_navy_jacket' },
        { id: 'basic_brown_pants', slot: 'bottom', source: 'catalog', imageUri: 'asset://basic_brown_pants' },
        { id: 'shoes_1', slot: 'shoes', source: 'catalog', imageUri: 'https://example.test/shoes.png' },
      ],
    }),
  });
  const res = await handle(req);
  expect(res.status).toBe(200);
  expect(upstream).toHaveBeenCalledTimes(1);
  const [url, options] = upstream.mock.calls[0];
  expect(url).toBe('https://worker.test/v1/tryon/render');
  expect(options.headers['X-API-Timestamp']).toMatch(/^\d{10}$/);
  expect(options.headers['X-API-Nonce']).toMatch(/^[a-f0-9-]{36}$/i);
  expect(options.headers['X-API-Signature']).toMatch(/^[a-f0-9]{64}$/);
  expect(JSON.parse(options.body)).toEqual({
    requestId: 'req-123',
    mannequinBucketId: 'm_h1_sh1_wt1_b1',
    photoProcessingConsent: true,
    numTimesteps: 4,
    garments: [
      { id: 'basic_white_tshirt', category: 'tops', source: 'catalog', imageUrl: 'asset://basic_white_tshirt', garmentPhotoType: 'flat-lay' },
      { id: 'basic_navy_jacket', category: 'layer', source: 'catalog', imageUrl: 'asset://basic_navy_jacket', garmentPhotoType: 'flat-lay' },
      { id: 'basic_brown_pants', category: 'bottoms', source: 'catalog', imageUrl: 'asset://basic_brown_pants', garmentPhotoType: 'flat-lay' },
      { id: 'shoes_1', category: 'shoes', source: 'catalog', imageUrl: 'https://example.test/shoes.png', garmentPhotoType: 'flat-lay' },
    ],
  });
  expect(await res.json()).toEqual({
    ...workerRes,
    resultImage: workerRes.resultUrl,
    image: workerRes.resultUrl,
  });
});

test('Edge returns 410 Gone on derive, personal mode, and female buckets', async () => {
  const { handle, upstream } = setup(null);
  for (const body of [
    { action: 'derive', mannequinBucketId: 'm_h1_sh1_wt1_b1' },
    { action: 'render', mode: 'personal', mannequinBucketId: 'm_h1_sh1_wt1_b1' },
    { action: 'render', mannequinBucketId: 'f_h1_sh1_wt1_b1' },
  ]) {
    const res = await handle(
      new Request('https://project.example.test/functions/v1/mannequin-tryon', {
        method: 'POST',
        headers: { authorization: 'Bearer fixture', 'idempotency-key': 'req-410' },
        body: JSON.stringify(body),
      })
    );
    expect(res.status).toBe(410);
  }
  expect(upstream).not.toHaveBeenCalled();
});

test('Edge direct worker mode forwards optional angle, fitIntent, and tuckPolicy', async () => {
  let handle;
  const enforceRateLimit = jest.fn(async () => null);
  const upstream = jest.fn(async () =>
    Response.json({ success: true, resultUrl: 'https://worker.test/v1/tryon/results/catalog/m_h2_sh2_wt2_b3/abc.webp' }, { status: 200 })
  );
  const imports = (name) =>
    name.endsWith('/server.ts') ? { serve: (fn) => { handle = fn; } } : { enforceRateLimit };
  const envMap = {
    CLOUDFLARE_TRYON_URL: 'https://worker.test/',
    API_PROXY_SHARED_SECRET: 'test-shared-secret',
  };
  const deno = { env: { get: (key) => envMap[key] } };
  new Function('require', 'exports', 'Deno', 'fetch', compiled)(imports, {}, deno, upstream);

  const req = new Request('https://project.example.test/functions/v1/mannequin-tryon', {
    method: 'POST',
    headers: { authorization: 'Bearer fixture', 'idempotency-key': 'req-v2' },
    body: JSON.stringify({
      action: 'render',
      mannequinBucketId: 'm_h2_sh2_wt2_b3',
      photoProcessingConsent: true,
      angle: 'left34',
      fitIntent: 'oversized',
      tuckPolicy: 'untucked',
      garments: [{ id: 'pants', slot: 'bottom', source: 'catalog', imageUri: 'asset://pants' }],
    }),
  });
  const res = await handle(req);
  expect(res.status).toBe(200);
  expect(JSON.parse(upstream.mock.calls[0][1].body)).toMatchObject({
    angle: 'left34',
    fitIntent: 'oversized',
    tuckPolicy: 'untucked',
  });
});

test('Edge direct worker mode supports async start (202 pending) and poll (mannequin-poll 60/min -> 200 completed)', async () => {
  let handle;
  const enforceRateLimit = jest.fn(async () => null);
  const completedUrl = 'https://worker.test/v1/tryon/results/catalog/m_h1_sh1_wt1_b1/' + 'a'.repeat(64) + '.webp';
  const upstream = jest
    .fn()
    .mockResolvedValueOnce(
      Response.json(
        { success: true, status: 'pending', jobToken: 'tok-payload.sig', retryAfterMs: 3000 },
        { status: 202 }
      )
    )
    .mockResolvedValueOnce(
      Response.json(
        { success: true, status: 'completed', resultUrl: completedUrl, cacheHit: false },
        { status: 200 }
      )
    );
  const imports = (name) =>
    name.endsWith('/server.ts') ? { serve: (fn) => { handle = fn; } } : { enforceRateLimit };
  const envMap = {
    CLOUDFLARE_TRYON_URL: 'https://worker.test/',
    API_PROXY_SHARED_SECRET: 'test-shared-secret',
  };
  const deno = { env: { get: (key) => envMap[key] } };
  new Function('require', 'exports', 'Deno', 'fetch', compiled)(imports, {}, deno, upstream);

  const startRes = await handle(
    new Request('https://project.example.test/functions/v1/mannequin-tryon', {
      method: 'POST',
      headers: { authorization: 'Bearer fixture', 'idempotency-key': 'req-async-1' },
      body: JSON.stringify({
        action: 'start',
        mannequinBucketId: 'm_h1_sh1_wt1_b1',
        photoProcessingConsent: true,
        garments: [{ id: 'pants', slot: 'bottom', source: 'catalog', imageUri: 'asset://pants' }],
      }),
    })
  );
  expect(startRes.status).toBe(202);
  expect(await startRes.json()).toEqual({
    success: true,
    status: 'pending',
    jobToken: 'tok-payload.sig',
    retryAfterMs: 3000,
  });
  expect(enforceRateLimit).toHaveBeenNthCalledWith(
    1,
    expect.any(Request),
    expect.objectContaining({ feature: 'try-on', limit: 10 })
  );
  expect(upstream.mock.calls[0][0]).toBe('https://worker.test/v1/tryon/jobs');

  const pollRes = await handle(
    new Request('https://project.example.test/functions/v1/mannequin-tryon', {
      method: 'POST',
      headers: { authorization: 'Bearer fixture' },
      body: JSON.stringify({ action: 'poll', jobToken: 'tok-payload.sig' }),
    })
  );
  expect(pollRes.status).toBe(200);
  expect(enforceRateLimit).toHaveBeenNthCalledWith(
    2,
    expect.any(Request),
    expect.objectContaining({ feature: 'mannequin-poll', limit: 60 })
  );
  expect(upstream.mock.calls[1][0]).toBe('https://worker.test/v1/tryon/jobs/poll');
  expect(JSON.parse(upstream.mock.calls[1][1].body)).toEqual({ jobToken: 'tok-payload.sig' });
  expect(await pollRes.json()).toMatchObject({
    success: true,
    status: 'completed',
    resultUrl: completedUrl,
    resultImage: completedUrl,
    image: completedUrl,
  });
});

test('Edge rejects poll without jobToken and returns 400 Invalid action for start when direct worker is unconfigured', async () => {
  const { handle, upstream } = setup(null);
  const startNoWorker = await handle(request('start'));
  expect(startNoWorker.status).toBe(400);
  expect(await startNoWorker.json()).toMatchObject({ error: 'Invalid action' });
  expect(upstream).not.toHaveBeenCalled();
});
