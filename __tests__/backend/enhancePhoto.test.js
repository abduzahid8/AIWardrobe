/** @jest-environment node */
// Contract tests for ai-process `operation: 'enhance_photo'` (studio white background +
// dewrinkle) executed against the real Edge source via transpile, as in scanAdmission.test.js.
const fs = require('fs'),
  path = require('path'),
  ts = require('typescript');
const { PNG } = require('pngjs');
const jpeg = require('jpeg-js');

const entry = path.resolve(__dirname, '../../backend/supabase/functions/ai-process/index.ts');
const source = fs.readFileSync(entry, 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
}).outputText;

const SECRET_GEMINI = 'gem-secret-key-9f3a';
const SECRET_REPLICATE = 'rep-secret-token-7b1c';

/**
 * Load the handler. `env` seeds Deno.env, `config` seeds app_config rows (key -> value),
 * `fetchImpl(url, options)` fakes provider traffic.
 */
function load({ env = {}, config = {}, denial = null, fetchImpl } = {}) {
  let handler;
  const admission = jest.fn(async () => denial);
  const configReads = [];
  const fetchMock = jest.fn(fetchImpl || (async () => new Response('', { status: 500 })));
  const logs = [];
  const log = (...args) => logs.push(args);
  const from = (table) => {
    let selected = null;
    const query = {
      select: () => query,
      eq: (_column, key) => {
        selected = key;
        return query;
      },
      single: async () => {
        configReads.push({ table, key: selected });
        const value = config[selected];
        return value === undefined
          ? { data: null, error: { message: 'no rows' } }
          : { data: { value }, error: null };
      },
    };
    return query;
  };
  const effectiveEnv = {
    SUPABASE_URL: 'https://fixture.supabase.co',
    SUPABASE_SERVICE_ROLE_KEY: 'fixture-service-key',
    ...env,
  };
  new Function('require', 'exports', 'Deno', 'console', 'fetch', compiled)(
    (name) => {
      if (name.includes('server.ts')) return { serve: (fn) => (handler = fn) };
      if (name.includes('rateLimit')) return { enforceRateLimit: admission };
      if (name.includes('supabase-js')) return { createClient: () => ({ from }) };
      if (name.includes('pngjs')) return require('pngjs');
      if (name.includes('jpeg-js')) return require('jpeg-js');
      if (name === 'node:buffer') return require(name);
      return {};
    },
    {},
    { env: { get: (key) => effectiveEnv[key] } },
    { log, error: log, warn: log },
    fetchMock
  );
  return { handler, admission, configReads, fetchMock, logs };
}

const request = (body) =>
  new Request('https://fixture.invalid', {
    method: 'POST',
    headers: { Authorization: 'Bearer fixture' },
    body: JSON.stringify(body),
  });

const SIZE = 40;
const GARMENT = [20, 40, 120];
const OFF_WHITE_FABRIC = [241, 241, 241];

function setPixel(png, x, y, [r, g, b], a = 255) {
  const i = (y * png.width + x) * 4;
  png.data[i] = r;
  png.data[i + 1] = g;
  png.data[i + 2] = b;
  png.data[i + 3] = a;
}
function getPixel(decoded, x, y) {
  const i = (y * decoded.width + x) * 4;
  return Array.from(decoded.data.slice(i, i + 4));
}

/** Opaque near-white backdrop with a dark-blue garment ring enclosing off-white fabric. */
function studioPng(backdrop = [246, 246, 246]) {
  const png = new PNG({ width: SIZE, height: SIZE });
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) setPixel(png, x, y, backdrop);
  for (let y = 10; y < 30; y++) for (let x = 10; x < 30; x++) setPixel(png, x, y, GARMENT);
  for (let y = 15; y < 25; y++) for (let x = 15; x < 25; x++) setPixel(png, x, y, OFF_WHITE_FABRIC);
  return PNG.sync.write(png);
}
/** Cutout with transparent background and one half-transparent edge pixel. */
function cutoutPng() {
  const png = new PNG({ width: SIZE, height: SIZE });
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) setPixel(png, x, y, [0, 0, 0], 0);
  for (let y = 10; y < 30; y++) for (let x = 10; x < 30; x++) setPixel(png, x, y, GARMENT);
  setPixel(png, 5, 5, [0, 0, 0], 128);
  return PNG.sync.write(png);
}
function inputJpegBase64() {
  const data = Buffer.alloc(SIZE * SIZE * 4, 200);
  return jpeg.encode({ width: SIZE, height: SIZE, data }, 90).data.toString('base64');
}
const decodePngDataUrl = (url) => PNG.sync.read(Buffer.from(url.split(',')[1], 'base64'));
const decodeJpegDataUrl = (url) =>
  jpeg.decode(Buffer.from(url.split(',')[1], 'base64'), { useTArray: true });

const geminiOk = (pngBuffer) =>
  new Response(
    JSON.stringify({
      candidates: [
        {
          content: {
            parts: [
              { text: 'here you go' },
              { inlineData: { mimeType: 'image/png', data: pngBuffer.toString('base64') } },
            ],
          },
        },
      ],
    }),
    { status: 200 }
  );

const isGemini = (url) => String(url).startsWith('https://generativelanguage.googleapis.com/');
const isReplicateCreate = (url) => String(url).startsWith('https://api.replicate.com/v1/models/');

describe('enhance_photo validation precedes admission, config and providers', () => {
  const invalid = [
    ['missing image', { operation: 'enhance_photo' }],
    ['non-string image', { operation: 'enhance_photo', image: 12 }],
    ['not base64', { operation: 'enhance_photo', image: '***not base64***' }],
    ['not an image', { operation: 'enhance_photo', image: Buffer.from('hello world').toString('base64') }],
    ['truncated jpeg', { operation: 'enhance_photo', image: Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00]).toString('base64') }],
    ['unsupported background', { operation: 'enhance_photo', image: inputJpegBase64(), backgroundHex: '#000000' }],
    ['bad output format', { operation: 'enhance_photo', image: inputJpegBase64(), outputFormat: 'gif' }],
    ['bad dewrinkle type', { operation: 'enhance_photo', image: inputJpegBase64(), dewrinkle: 'yes' }],
    ['oversize', { operation: 'enhance_photo', image: 'A'.repeat(15 * 1024 * 1024) }],
  ];
  test.each(invalid)('%s returns 400 without admission, config or fetch', async (_name, body) => {
    const { handler, admission, configReads, fetchMock } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
    });
    const response = await handler(request(body));
    expect(response.status).toBe(400);
    expect(admission).not.toHaveBeenCalled();
    expect(configReads).toEqual([]);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test('unknown operation is rejected before admission', async () => {
    const { handler, admission } = load();
    const response = await handler(request({ operation: 'enhance_everything', image: 'AA==' }));
    expect(response.status).toBe(400);
    expect(admission).not.toHaveBeenCalled();
  });

  test('admission denial is returned before config or providers', async () => {
    const { handler, admission, configReads, fetchMock } = load({
      denial: new Response('{"error":"denied"}', { status: 429 }),
    });
    const response = await handler(request({ operation: 'enhance_photo', imageBase64: inputJpegBase64() }));
    expect(response.status).toBe(429);
    expect(admission).toHaveBeenCalledWith(
      expect.any(Request),
      expect.objectContaining({ feature: 'ai-process', limit: 20 })
    );
    expect(configReads).toEqual([]);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe('enhance_photo via Gemini', () => {
  test('primary success snaps the border backdrop to #FFFFFF and keeps interior fabric', async () => {
    const { handler, fetchMock, admission, configReads } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI, REPLICATE_API_TOKEN: SECRET_REPLICATE },
      fetchImpl: async () => geminiOk(studioPng()),
    });
    const response = await handler(
      request({ operation: 'enhance_photo', image: `data:image/jpeg;base64,${inputJpegBase64()}`, outputFormat: 'png' })
    );
    const body = await response.json();
    expect(response.status).toBe(200);
    expect(admission).toHaveBeenCalledTimes(1);
    expect(configReads).toEqual([]); // both secrets came from env
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(body).toMatchObject({
      success: true,
      provider: 'gemini',
      mimeType: 'image/png',
      width: SIZE,
      height: SIZE,
      dewrinkled: true,
      backgroundHex: '#FFFFFF',
    });
    expect(typeof body.latencyMs).toBe('number');
    expect(body.enhancedUrl).toBe(body.enhancedImageDataUrl);
    expect(body.cutoutUrl).toBe(body.enhancedImageDataUrl);

    const out = decodePngDataUrl(body.enhancedImageDataUrl);
    for (const [x, y] of [[0, 0], [SIZE - 1, 0], [0, SIZE - 1], [SIZE - 1, SIZE - 1], [5, 20], [35, 20], [20, 5]]) {
      expect(getPixel(out, x, y)).toEqual([255, 255, 255, 255]);
    }
    // Garment and the enclosed off-white fabric are untouched (not border-connected).
    expect(getPixel(out, 12, 12)).toEqual([...GARMENT, 255]);
    expect(getPixel(out, 20, 20)).toEqual([...OFF_WHITE_FABRIC, 255]);
  });

  test('request uses native fetch, identity-locked prompt, IMAGE modality and header auth', async () => {
    const { handler, fetchMock } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI, GEMINI_IMAGE_EDIT_MODEL: 'gemini-test-image' },
      fetchImpl: async () => geminiOk(studioPng()),
    });
    await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe('https://generativelanguage.googleapis.com/v1beta/models/gemini-test-image:generateContent');
    expect(url).not.toContain(SECRET_GEMINI);
    expect(options.headers['x-goog-api-key']).toBe(SECRET_GEMINI);
    expect(options.signal).toBeDefined();
    const sent = JSON.parse(options.body);
    expect(sent.generationConfig.responseModalities).toEqual(['IMAGE']);
    const parts = sent.contents[0].parts;
    expect(parts.find((p) => p.inlineData).inlineData.mimeType).toBe('image/jpeg');
    const prompt = parts.find((p) => p.text).text;
    expect(prompt).toMatch(/#FFFFFF/);
    expect(prompt).toMatch(/wrinkles/i);
    expect(prompt).toMatch(/logos/i);
  });

  test('default model and dewrinkle:false prompt keep garment as photographed', async () => {
    const { handler, fetchMock } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      fetchImpl: async () => geminiOk(studioPng()),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64(), dewrinkle: false }));
    expect(fetchMock.mock.calls[0][0]).toContain('/models/gemini-2.5-flash-image:generateContent');
    expect((await response.json()).dewrinkled).toBe(false);
    const prompt = JSON.parse(fetchMock.mock.calls[0][1].body).contents[0].parts.find((p) => p.text).text;
    expect(prompt).not.toMatch(/iron out wrinkles/i);
  });

  test('default jpeg output is a real high-quality JPEG with pure white border', async () => {
    const { handler } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      fetchImpl: async () => geminiOk(studioPng([243, 244, 243])),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    const body = await response.json();
    expect(body.mimeType).toBe('image/jpeg');
    expect(body.enhancedImageDataUrl.startsWith('data:image/jpeg;base64,')).toBe(true);
    const out = decodeJpegDataUrl(body.enhancedImageDataUrl);
    expect(getPixel(out, 0, 0).slice(0, 3)).toEqual([255, 255, 255]);
    expect(getPixel(out, SIZE - 1, SIZE - 1).slice(0, 3)).toEqual([255, 255, 255]);
    // Dark garment survives JPEG (within codec tolerance).
    const garment = getPixel(out, 12, 12);
    expect(Math.abs(garment[2] - GARMENT[2])).toBeLessThan(12);
  });

  test('db-only gemini key (gemini_token) is read in parallel and a missing row never fails', async () => {
    const { handler, configReads } = load({
      env: {},
      config: { gemini_token: SECRET_GEMINI }, // no gemini_api_key row, no replicate_token row
      fetchImpl: async () => geminiOk(studioPng()),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(200);
    expect(configReads.map((r) => r.key).sort()).toEqual(['gemini_api_key', 'gemini_token', 'replicate_token']);
  });

  test('env GEMINI_API_KEY succeeds even when app_config has no replicate_token or gemini_token row', async () => {
    const { handler, configReads } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      config: {},
      fetchImpl: async () => geminiOk(studioPng()),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(200);
    expect(configReads.map((r) => r.key)).toEqual(['replicate_token']);
  });

  test('Gemini 45s timeout aborts stalled request and fails closed cleanly', async () => {
    jest.useFakeTimers();
    try {
      const { handler, fetchMock } = load({
        env: { GEMINI_API_KEY: SECRET_GEMINI },
        fetchImpl: (_url, options) =>
          new Promise((_resolve, reject) =>
            options.signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
          ),
      });
      const pending = handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
      await jest.advanceTimersByTimeAsync(10);
      expect(fetchMock).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(45000);
      const response = await pending;
      expect(response.status).toBe(503);
      expect(await response.json()).toEqual({ success: false, error: 'enhance_unavailable' });
    } finally {
      jest.useRealTimers();
    }
  });
});

describe('enhance_photo via Replicate fallback', () => {
  function replicateFetch({ createResponse, onPoll, geminiResponse } = {}) {
    return async (url, options = {}) => {
      if (isGemini(url)) return geminiResponse ? geminiResponse() : new Response('upstream-secret-detail', { status: 500 });
      if (isReplicateCreate(url) || String(url) === 'https://api.replicate.com/v1/predictions') {
        return createResponse();
      }
      if (String(url).startsWith('https://api.replicate.com/v1/predictions/')) return onPoll(url, options);
      if (String(url).startsWith('https://replicate.delivery/')) {
        return new Response(cutoutPng(), { status: 200 });
      }
      return new Response('', { status: 404 });
    };
  }
  const succeeded = () =>
    new Response(
      JSON.stringify({ id: 'p1', status: 'succeeded', output: 'https://replicate.delivery/out.png' }),
      { status: 201 }
    );

  test('Gemini failure falls back to Replicate with Prefer: wait=55 and composites alpha onto #FFFFFF', async () => {
    const { handler, fetchMock, configReads } = load({
      env: {},
      config: { gemini_api_key: SECRET_GEMINI, replicate_token: SECRET_REPLICATE },
      fetchImpl: replicateFetch({ createResponse: succeeded }),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64(), outputFormat: 'png' }));
    const body = await response.json();
    expect(response.status).toBe(200);
    expect(body.provider).toBe('replicate');
    expect(configReads.length).toBe(3);

    const create = fetchMock.mock.calls.find(([url]) => isReplicateCreate(url));
    expect(create[0]).toBe('https://api.replicate.com/v1/models/bria/remove-background/predictions');
    expect(create[1].headers.Prefer).toBe('wait=55');
    expect(create[1].headers.Authorization).toBe(`Token ${SECRET_REPLICATE}`);
    // wait=55 returned a finished prediction: no polling at all.
    expect(fetchMock.mock.calls.some(([url]) => String(url).startsWith('https://api.replicate.com/v1/predictions/'))).toBe(false);

    const out = decodePngDataUrl(body.enhancedImageDataUrl);
    expect(getPixel(out, 0, 0)).toEqual([255, 255, 255, 255]);
    expect(getPixel(out, 20, 20)).toEqual([...GARMENT, 255]);
    // alpha 128 black over white -> mid grey, fully opaque
    const edge = getPixel(out, 5, 5);
    expect(edge[3]).toBe(255);
    expect(edge[0]).toBeGreaterThan(120);
    expect(edge[0]).toBeLessThan(135);
  });

  test('pinned version model uses /v1/predictions with version', async () => {
    const { handler, fetchMock } = load({
      env: { REPLICATE_API_TOKEN: SECRET_REPLICATE, REPLICATE_BG_REMOVAL_MODEL: 'owner/name:abc123' },
      fetchImpl: replicateFetch({ createResponse: succeeded }),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(200);
    const create = fetchMock.mock.calls.find(([url]) => String(url) === 'https://api.replicate.com/v1/predictions');
    expect(JSON.parse(create[1].body).version).toBe('abc123');
  });

  test('bounded poll only while starting/processing, using a validated prediction id', async () => {
    let polls = 0;
    const { handler, fetchMock } = load({
      env: { REPLICATE_API_TOKEN: SECRET_REPLICATE },
      fetchImpl: replicateFetch({
        createResponse: () => new Response(JSON.stringify({ id: 'abc', status: 'processing' }), { status: 201 }),
        onPoll: () => {
          polls += 1;
          return new Response(
            JSON.stringify({ id: 'abc', status: 'succeeded', output: ['https://replicate.delivery/out.png'] }),
            { status: 200 }
          );
        },
      }),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(200);
    expect(polls).toBe(1);
    expect(fetchMock.mock.calls.map(([url]) => String(url))).toContain('https://api.replicate.com/v1/predictions/abc');
  });

  test('prediction without id is never polled (no predictions/undefined) and fails closed', async () => {
    const { handler, fetchMock } = load({
      env: { REPLICATE_API_TOKEN: SECRET_REPLICATE },
      fetchImpl: replicateFetch({
        createResponse: () => new Response(JSON.stringify({ status: 'starting' }), { status: 201 }),
        onPoll: () => {
          throw new Error('must not poll');
        },
      }),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(503);
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes('undefined'))).toBe(false);
    expect(fetchMock.mock.calls.length).toBe(1);
  });

  test.each(['remove_bg', 'all'])('legacy %s never polls predictions/undefined when creation returns no id', async (operation) => {
    const { handler, fetchMock } = load({
      env: {},
      config: { nvidia_token: 'nv-token', replicate_token: SECRET_REPLICATE },
      fetchImpl: async (url) => {
        if (String(url).startsWith('https://integrate.api.nvidia.com/')) {
          return new Response(
            JSON.stringify({
              choices: [{ message: { content: JSON.stringify({ category: 'shirt', section: 'tops', style: 'casual', color: 'white', material: 'cotton', description: 'A shirt.' }) } }],
            })
          );
        }
        return new Response(JSON.stringify({ error: 'bad token' }), { status: 401 });
      },
    });
    const response = await handler(request({ operation, image: 'AA==' }));
    expect(response.status).toBe(200);
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes('undefined'))).toBe(false);
    expect(fetchMock.mock.calls.every(([url]) => !String(url).startsWith('https://api.replicate.com/v1/predictions/'))).toBe(true);
  });
});

describe('enhance_photo fails closed without leaking secrets', () => {
  const assertNoLeak = async (response, logs) => {
    const text = await response.clone().text();
    for (const secret of [SECRET_GEMINI, SECRET_REPLICATE, 'upstream-secret-detail']) {
      expect(text).not.toContain(secret);
      expect(JSON.stringify(logs)).not.toContain(secret);
    }
  };

  test('both providers failing returns 503 enhance_unavailable', async () => {
    const { handler, logs } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI, REPLICATE_API_TOKEN: SECRET_REPLICATE },
      fetchImpl: async () => new Response('upstream-secret-detail', { status: 500 }),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(503);
    expect(await response.clone().json()).toEqual({ success: false, error: 'enhance_unavailable' });
    await assertNoLeak(response, logs);
  });

  test('no configured provider returns 503', async () => {
    const { handler } = load({ env: {}, config: {} });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(503);
    expect((await response.json()).error).toBe('enhance_unavailable');
  });

  test('undecodable provider output returns 503 and never a fabricated image', async () => {
    const { handler, logs } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ candidates: [{ content: { parts: [{ inlineData: { mimeType: 'image/png', data: Buffer.from('not-an-image').toString('base64') } }] } }] }),
          { status: 200 }
        ),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(503);
    expect((await response.clone().json()).enhancedImageDataUrl).toBeUndefined();
    await assertNoLeak(response, logs);
  });

  test('Gemini text-only answer (no image) falls through to 503', async () => {
    const { handler } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      fetchImpl: async () => new Response(JSON.stringify({ candidates: [{ content: { parts: [{ text: 'I cannot' }] } }] }), { status: 200 }),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(503);
  });
});

describe('classification config reads stay minimal', () => {
  const classifyOk = () =>
    new Response(
      JSON.stringify({
        choices: [{ message: { content: JSON.stringify({ category: 'shirt', section: 'tops', style: 'casual', color: 'white', material: 'cotton', description: 'White shirt.' }) } }],
      })
    );
  test.each(['classify', 'describe'])('%s only reads nvidia_token', async (operation) => {
    const { handler, configReads } = load({
      env: {},
      config: { nvidia_token: 'nv-token', replicate_token: SECRET_REPLICATE },
      fetchImpl: async () => classifyOk(),
    });
    const response = await handler(request({ operation, image: 'AA==' }));
    expect(response.status).toBe(200);
    expect(configReads.map((r) => r.key)).toEqual(['nvidia_token']);
  });
  test('classify_frames only reads nvidia_token', async () => {
    const { handler, configReads } = load({
      env: {},
      config: { nvidia_token: 'nv-token' },
      fetchImpl: async () => classifyOk(),
    });
    const response = await handler(request({ operation: 'classify_frames', frames: ['AA==', 'BB=='] }));
    expect(response.status).toBe(200);
    expect(configReads.map((r) => r.key)).toEqual(['nvidia_token']);
  });
});
