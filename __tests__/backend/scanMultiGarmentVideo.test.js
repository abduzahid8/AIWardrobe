/** @jest-environment node */
const fs = require('fs');
const path = require('path');
const ts = require('typescript');
const jpeg = require('jpeg-js');
const { PNG } = require('pngjs');

const entry =
  process.env.SCAN_MULTI_GARMENT_SOURCE ||
  path.resolve(__dirname, '../../backend/supabase/functions/ai-process/index.ts');

function load(provider, denial = null, overrides = {}) {
  let handler;
  const admission = jest.fn(async () => denial);
  const fetchMock = jest.fn(provider);
  const configValues = overrides.config || {};
  const envValues = overrides.env || {};
  const readConfigFor = (key) => async () => {
    if (Object.prototype.hasOwnProperty.call(configValues, key)) {
      const val = configValues[key];
      return { data: val ? { value: val } : null, error: val ? null : { message: 'not_found' } };
    }
    return {
      data: { value: 'fixture-token', diagnostic: 'sensitive-fixture' },
      error: null,
    };
  };
  const readConfig = jest.fn(readConfigFor('nvidia_token'));
  const makeQuery = () => {
    let key = 'nvidia_token';
    const q = {
      select: () => q,
      eq: (_col, val) => {
        key = val;
        return q;
      },
      single: () => (key === 'nvidia_token' ? readConfig() : readConfigFor(key)()),
    };
    return q;
  };
  const logs = [];
  const compiled = ts.transpileModule(fs.readFileSync(entry, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText;

  new Function('require', 'exports', 'Deno', 'console', 'fetch', compiled)(
    (name) => {
      if (name.includes('server.ts')) return { serve: (fn) => (handler = fn) };
      if (name.includes('rateLimit')) return { enforceRateLimit: admission };
      if (name.includes('supabase-js')) return { createClient: () => ({ from: makeQuery }) };
      if (name.includes('jpeg-js')) return jpeg;
      if (name.includes('pngjs')) return { PNG };
      if (name === 'node:buffer') return require('node:buffer');
      return {};
    },
    {},
    { env: { get: (k) => (Object.prototype.hasOwnProperty.call(envValues, k) ? envValues[k] : 'fixture-config') } },
    { log: (...args) => logs.push(args), error: () => {}, warn: () => {} },
    fetchMock
  );

  return { handler, fetchMock, admission, readConfig, logs };
}

const makeRequest = (body) =>
  new Request('https://fixture.invalid', {
    method: 'POST',
    headers: { Authorization: 'Bearer fixture' },
    body: JSON.stringify(body),
  });

const envelope = (content) =>
  new Response(
    JSON.stringify({
      choices: [
        {
          message: {
            content: typeof content === 'string' ? content : JSON.stringify(content),
          },
        },
      ],
    })
  );

function makeJpegDataUrl(width, height, drawFn) {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b] = drawFn(x, y);
      const idx = (y * width + x) * 4;
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
    }
  }
  const encoded = jpeg.encode({ data: rgba, width, height }, 95);
  return `data:image/jpeg;base64,${Buffer.from(encoded.data).toString('base64')}`;
}

function makePngDataUrl(width, height, drawFn) {
  const png = new PNG({ width, height });
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b, a = 255] = drawFn(x, y);
      const idx = (y * width + x) * 4;
      png.data[idx] = r;
      png.data[idx + 1] = g;
      png.data[idx + 2] = b;
      png.data[idx + 3] = a;
    }
  }
  return `data:image/png;base64,${PNG.sync.write(png).toString('base64')}`;
}

function decodeDataUrl(dataUrl) {
  const base64 = dataUrl.split(',')[1];
  return jpeg.decode(Buffer.from(base64, 'base64'), { useTArray: true });
}

describe('ai-process digitize_wardrobe_frames', () => {
  describe('pre-quota admission validation', () => {
    test.each([
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], image: 'AA==' },
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], image: null },
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], image: '' },
      { operation: 'digitize_wardrobe_frames' },
      { operation: 'digitize_wardrobe_frames', frames: null },
      { operation: 'digitize_wardrobe_frames', frames: 'AA==' },
      { operation: 'digitize_wardrobe_frames', frames: [] },
      { operation: 'digitize_wardrobe_frames', frames: new Array(9).fill('AA==') },
      { operation: 'digitize_wardrobe_frames', frames: [''] },
      { operation: 'digitize_wardrobe_frames', frames: ['   '] },
      { operation: 'digitize_wardrobe_frames', frames: [123] },
      { operation: 'digitize_wardrobe_frames', frames: ['AA==', null] },
      { operation: 'digitize_wardrobe_frames', frames: ['not-valid-base64!'] },
      { operation: 'digitize_wardrobe_frames', frames: ['A'] },
      { operation: 'digitize_wardrobe_frames', frames: ['AAA=='] },
      { operation: 'digitize_wardrobe_frames', frames: ['data:text/plain;base64,SGVsbG8='] },
      { operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,'] },
      { operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,bad value!'] },
      { operation: 'digitize_wardrobe_frames', frames: ['A'.repeat(8_000_001)] },
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], timestampsMs: null },
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], timestampsMs: '0' },
      { operation: 'digitize_wardrobe_frames', frames: ['AA==', 'BB=='], timestampsMs: [0] },
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], timestampsMs: [-1] },
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], timestampsMs: ['0'] },
      { operation: 'digitize_wardrobe_frames', frames: ['AA=='], timestampsMs: [null] },
    ])('rejects invalid payload %j with 400 before enforceRateLimit', async (body) => {
      const { handler, admission, readConfig, fetchMock } = load(async () => envelope({ items: [] }));
      const response = await handler(makeRequest(body));
      expect(response.status).toBe(400);
      expect(admission).not.toHaveBeenCalled();
      expect(readConfig).not.toHaveBeenCalled();
      expect(fetchMock).not.toHaveBeenCalled();
    });

    test.each([403, 429, 503])('admission denial %s short-circuits before config or provider', async (status) => {
      const { handler, admission, readConfig, fetchMock } = load(
        async () => envelope({ items: [] }),
        new Response('{"error":"denied"}', { status })
      );
      const response = await handler(
        makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['AA=='], timestampsMs: [0] })
      );
      expect(response.status).toBe(status);
      expect(admission).toHaveBeenCalledWith(
        expect.any(Request),
        expect.objectContaining({ feature: 'ai-process', limit: 20 })
      );
      expect(readConfig).not.toHaveBeenCalled();
      expect(fetchMock).not.toHaveBeenCalled();
    });
  });

  test('calls NVIDIA Nemotron VL endpoint with expected model, temperature, max_tokens, and bound image', async () => {
    const { handler, fetchMock, admission } = load(async () =>
      envelope({
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'oxford shirt',
            style: 'semi_classic',
            color: 'white',
            colorHex: '#FFFFFF',
            pattern: 'solid',
            material: 'cotton',
            description: 'Crisp white cotton oxford shirt.',
            confidence: 0.94,
            bbox: [0.1, 0.1, 0.3, 0.6],
          },
        ],
      })
    );

    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA=='],
        timestampsMs: [0],
      })
    );
    expect(response.status).toBe(200);
    expect(admission).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('https://integrate.api.nvidia.com/v1/chat/completions');
    expect(init.headers.Authorization).toBe('Bearer fixture-token');
    const sent = JSON.parse(init.body);
    expect(sent.model).toBe('nvidia/nemotron-3.5-super-vl-120b-a12b');
    expect(sent.temperature).toBe(0);
    expect(sent.max_tokens).toBe(1400);
    expect(sent.chat_template_kwargs).toEqual({ enable_thinking: false });
    expect(sent.messages.at(-1)).toMatchObject({
      role: 'user',
      content: expect.arrayContaining([
        { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,AA==' } },
      ]),
    });
  });

  test('parses, normalizes, clamps bboxes, filters non-garment props, and caps at 8 items', async () => {
    const rawItems = [
      {
        category: 'jeans',
        section: 'tops', // contradictory, should become bottoms
        specificType: 'slim selvedge jeans',
        style: 'casual',
        color: 'dark blue', // should normalize to navy
        colorHex: 'not-a-hex', // should fall back to navy canonical hex
        pattern: 'plain', // should normalize to solid
        material: 'null', // sentinel -> null
        description: '',
        confidence: 1.5, // clamped to 1
        bbox: [-0.1, 0.2, 0.5, 0.9], // clamped to [0, 0.2, 0.4, 0.8]
      },
      {
        category: 'hanger',
        section: 'accessories',
        specificType: 'wooden hanger',
        color: 'brown',
        bbox: [0.3, 0.02, 0.1, 0.1],
      },
      {
        color: 'white',
        bbox: [0.2, 0.2, 0.2, 0.2], // missing both category and specificType -> skipped
      },
      {
        category: 'blazer',
        section: 'outerwear',
        specificType: 'herringbone wool blazer',
        style: 'smart casual',
        color: 'charcoal',
        colorHex: '#333',
        pattern: 'herringbone',
        material: 'wool',
        description: 'Charcoal herringbone wool blazer.',
        confidence: 0.88,
        bbox: [0.45, 0.1, 0.35, 0.7],
      },
    ];
    for (let i = 0; i < 8; i++) {
      rawItems.push({
        category: 't-shirt',
        section: 'tops',
        specificType: `crew tee ${i}`,
        style: 'casual',
        color: 'white',
        colorHex: '#FAFAFA',
        pattern: 'solid',
        material: 'cotton',
        description: `White crew tee ${i}.`,
        confidence: 0.8,
        bbox: [0.05 * i, 0.1, 0.15, 0.4],
      });
    }

    const wrappedContent = `<think>ignored reasoning</think>\n\`\`\`json\n${JSON.stringify({ items: rawItems })}\n\`\`\``;
    const { handler } = load(async () => envelope(wrappedContent));

    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA=='],
      })
    );
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.success).toBe(true);
    expect(body.frames).toHaveLength(1);
    expect(body.frames[0].frameIndex).toBe(0);
    expect(body.frames[0].timestampMs).toBeUndefined();

    const items = body.frames[0].items;
    expect(items).toHaveLength(8);
    expect(items.some((item) => item.category === 'hanger')).toBe(false);

    expect(items[0]).toMatchObject({
      category: 'jeans',
      section: 'bottoms',
      specificType: 'slim selvedge jeans',
      style: 'casual',
      color: 'navy',
      colorHex: '#1B2A4A',
      pattern: 'solid',
      material: null,
      description: 'navy slim selvedge jeans',
      confidence: 1,
      bbox: [0, 0.2, 0.4, 0.8],
    });

    expect(items[1]).toMatchObject({
      category: 'blazer',
      section: 'outerwear',
      specificType: 'herringbone wool blazer',
      style: 'semi_classic',
      color: 'black',
      colorHex: '#333333',
      pattern: 'textured',
      material: 'wool',
      confidence: 0.88,
      bbox: [0.45, 0.1, 0.35, 0.7],
    });
  });

  test('handles empty closet frames cleanly with empty items array', async () => {
    let call = 0;
    const { handler } = load(async () => {
      call += 1;
      if (call === 1) return envelope({ items: [] });
      return envelope({
        items: [
          {
            category: 'coat',
            section: 'outerwear',
            specificType: 'camel overcoat',
            style: 'classic',
            color: 'camel',
            colorHex: '#C19A6B',
            pattern: 'solid',
            material: 'wool',
            description: 'Camel wool overcoat.',
            confidence: 0.91,
            bbox: [0.2, 0.1, 0.5, 0.8],
          },
        ],
      });
    });

    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA==', 'BB=='],
        timestampsMs: [500, 2000],
      })
    );
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.success).toBe(true);
    expect(body.frames).toHaveLength(2);
    expect(body.frames[0]).toEqual({ frameIndex: 0, timestampMs: 500, items: [] });
    expect(body.frames[1].frameIndex).toBe(1);
    expect(body.frames[1].timestampMs).toBe(2000);
    expect(body.frames[1].items).toHaveLength(1);
    expect(body.frames[1].items[0]).toMatchObject({
      category: 'coat',
      section: 'outerwear',
      color: 'beige',
      colorHex: '#C19A6B',
      style: 'semi_classic',
    });
  });

  test('crops real JPEG frames per bounding box with 6% margin, image clamping, and 32x32 minimum', async () => {
    // 200x160 image: red shirt left [20..70, 20..120], blue blazer right [120..180, 30..130], green badge top-left [4..14, 4..12]
    const rackDataUrl = makeJpegDataUrl(200, 160, (x, y) => {
      if (x >= 20 && x < 70 && y >= 20 && y < 120) return [230, 30, 30];
      if (x >= 120 && x < 180 && y >= 30 && y < 130) return [30, 50, 230];
      if (x >= 4 && x < 14 && y >= 4 && y < 12) return [30, 200, 60];
      return [245, 245, 245];
    });

    const { handler } = load(async () =>
      envelope({
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'red button-down shirt',
            style: 'casual',
            color: 'red',
            colorHex: '#E61E1E',
            pattern: 'solid',
            material: 'cotton',
            description: 'Red cotton shirt.',
            confidence: 0.95,
            bbox: [0.1, 0.125, 0.25, 0.625], // 50x100 px -> 6% pad: 3x6 px -> 56x112
          },
          {
            category: 'blazer',
            section: 'outerwear',
            specificType: 'blue blazer',
            style: 'formal',
            color: 'blue',
            colorHex: '#1E32E6',
            pattern: 'solid',
            material: 'wool',
            description: 'Blue wool blazer.',
            confidence: 0.92,
            bbox: [0.6, 0.1875, 0.3, 0.625], // 60x100 px -> 6% pad: 3.6x6 px -> 68x112
          },
          {
            category: 'hat',
            section: 'accessories',
            specificType: 'small green cap',
            style: 'casual',
            color: 'green',
            colorHex: '#1EC83C',
            pattern: 'solid',
            material: null,
            description: 'Small green cap.',
            confidence: 0.81,
            bbox: [0.02, 0.025, 0.05, 0.05], // 10x8 px -> min 32x32 clamped to [0..32, 0..32]
          },
          {
            category: 'belt',
            section: 'accessories',
            specificType: 'corner belt',
            style: 'casual',
            color: 'black',
            colorHex: '#1A1A1A',
            pattern: 'solid',
            material: 'leather',
            description: 'Corner belt.',
            confidence: 0.77,
            bbox: [0.95, 0.95, 0.1, 0.1], // clamped [0.95, 0.95, 0.05, 0.05] -> 10x8 px -> min 32x32 at [168..200, 128..160]
          },
        ],
      })
    );

    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: [rackDataUrl],
        timestampsMs: [1250],
      })
    );
    expect(response.status).toBe(200);
    const body = await response.json();
    const items = body.frames[0].items;
    expect(items).toHaveLength(4);

    for (const item of items) {
      expect(item.cropDataUrl).toMatch(/^data:image\/jpeg;base64,/);
    }

    const crop0 = decodeDataUrl(items[0].cropDataUrl);
    expect(crop0.width).toBe(56);
    expect(crop0.height).toBe(112);
    const mid0 = ((Math.floor(crop0.height / 2) * crop0.width + Math.floor(crop0.width / 2)) * 4);
    expect(crop0.data[mid0]).toBeGreaterThan(180);
    expect(crop0.data[mid0 + 2]).toBeLessThan(80);

    const crop1 = decodeDataUrl(items[1].cropDataUrl);
    expect(crop1.width).toBe(68);
    expect(crop1.height).toBe(112);
    const mid1 = ((Math.floor(crop1.height / 2) * crop1.width + Math.floor(crop1.width / 2)) * 4);
    expect(crop1.data[mid1 + 2]).toBeGreaterThan(180);
    expect(crop1.data[mid1]).toBeLessThan(80);

    const crop2 = decodeDataUrl(items[2].cropDataUrl);
    expect(crop2.width).toBe(32);
    expect(crop2.height).toBe(32);

    const crop3 = decodeDataUrl(items[3].cropDataUrl);
    expect(crop3.width).toBe(32);
    expect(crop3.height).toBe(32);
    expect(items[3].bbox).toEqual([0.95, 0.95, 0.05, 0.05]);
  });

  test('decodes PNG frames and encodes per-item crops as JPEG data URLs', async () => {
    const pngDataUrl = makePngDataUrl(120, 120, (x, y) =>
      x >= 30 && x < 90 && y >= 20 && y < 100 ? [40, 120, 200, 255] : [255, 255, 255, 0]
    );

    const { handler } = load(async () =>
      envelope({
        items: [
          {
            category: 'sweater',
            section: 'tops',
            specificType: 'blue knit sweater',
            style: 'casual',
            color: 'blue',
            colorHex: '#2878C8',
            pattern: 'textured',
            material: 'cotton',
            description: 'Blue knit sweater.',
            confidence: 0.9,
            bbox: [0.25, 0.1667, 0.5, 0.6667],
          },
        ],
      })
    );

    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: [pngDataUrl],
      })
    );
    expect(response.status).toBe(200);
    const body = await response.json();
    const cropUrl = body.frames[0].items[0].cropDataUrl;
    expect(cropUrl).toMatch(/^data:image\/jpeg;base64,/);
    const decodedCrop = decodeDataUrl(cropUrl);
    expect(decodedCrop.width).toBeGreaterThanOrEqual(60);
    expect(decodedCrop.height).toBeGreaterThanOrEqual(80);
  });

  test('processes 8 frames with bounded concurrency <= 3 while preserving frameIndex order', async () => {
    let inFlight = 0;
    let maxInFlight = 0;
    let callCounter = 0;

    const { handler, fetchMock, admission } = load(async (_url, init) => {
      const idx = callCounter++;
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      const delayMs = idx % 2 === 0 ? 30 : 5;
      await new Promise((resolve) => setTimeout(resolve, delayMs));
      inFlight -= 1;
      const sent = JSON.parse(init.body);
      const imageUrl = sent.messages.at(-1).content[0].image_url.url;
      return envelope({
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: `shirt-${imageUrl.slice(-4)}`,
            style: 'casual',
            color: 'white',
            colorHex: '#FFFFFF',
            pattern: 'solid',
            material: null,
            description: 'White shirt.',
            confidence: 0.85,
            bbox: [0.1, 0.1, 0.5, 0.7],
          },
        ],
      });
    });

    const frames = ['AA==', 'BB==', 'CC==', 'DD==', 'EE==', 'FF==', 'GG==', 'HH=='];
    const timestampsMs = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000];
    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames,
        timestampsMs,
      })
    );
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(admission).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledTimes(8);
    expect(maxInFlight).toBeGreaterThan(1);
    expect(maxInFlight).toBeLessThanOrEqual(3);
    expect(body.frames.map((f) => f.frameIndex)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(body.frames.map((f) => f.timestampMs)).toEqual(timestampsMs);
  });

  test.each([401, 429, 500])('returns 200 partial when one frame fails with HTTP %s and 503 when all frames fail without leaking private errors', async (status) => {
    let calls = 0;
    const { handler } = load(async () => {
      calls += 1;
      if (calls === 1) return envelope({ items: [] });
      return new Response('secret-upstream-stack-trace', { status });
    });

    const partialRes = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA==', 'BB=='],
      })
    );
    expect(partialRes.status).toBe(200);
    const partialBody = await partialRes.json();
    expect(partialBody.success).toBe(true);
    expect(partialBody.partial).toBe(true);
    expect(partialBody.failedFrames).toBe(1);
    expect(partialBody.frames[0]).toEqual({ frameIndex: 0, items: [] });
    expect(partialBody.frames[1]).toEqual({
      frameIndex: 1,
      items: [],
      failed: true,
      error: 'frame_analysis_failed',
    });
    expect(JSON.stringify(partialBody)).not.toContain('secret-upstream-stack-trace');

    const { handler: allFailHandler } = load(async () => new Response('secret-upstream-stack-trace', { status }));
    const allFailRes = await allFailHandler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA==', 'BB=='],
      })
    );
    expect(allFailRes.status).toBe(503);
    const body = await allFailRes.json();
    expect(body.success).toBe(false);
    expect(body.classification).toBeNull();
    expect(body.frames).toBeUndefined();
    expect(body.error).toBe('ai_classification_unavailable');
    expect(JSON.stringify(body)).not.toContain('secret-upstream-stack-trace');
  });

  test.each(['', 'not json', '{}', '{"items":"bad"}'])('returns 503 when NVIDIA emits invalid multi-garment output: %s', async (badContent) => {
    const { handler } = load(async () => envelope(badContent));
    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA=='],
      })
    );
    expect(response.status).toBe(503);
    const body = await response.json();
    expect(body.success).toBe(false);
    expect(body.error).toBe('ai_classification_unavailable');
  });

  test('enforces 45s timeout on stalled NVIDIA multi-garment request', async () => {
    jest.useFakeTimers();
    try {
      const { handler, fetchMock } = load(async (_url, options) => {
        return new Promise((_resolve, reject) => {
          options.signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      });

      const pending = handler(
        makeRequest({
          operation: 'digitize_wardrobe_frames',
          frames: ['AA=='],
        })
      );
      for (let i = 0; i < 30; i++) await Promise.resolve();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      await jest.advanceTimersByTimeAsync(45000);
      const response = await pending;
      expect(response.status).toBe(503);
      expect((await response.json()).error).toBe('ai_classification_unavailable');
    } finally {
      jest.useRealTimers();
    }
  });

  test('accepts exact 8_000_000 char valid base64 frame boundary and preserves existing classify operation', async () => {
    const { handler, admission, fetchMock } = load(async (_url, init) => {
      const sent = JSON.parse(init.body);
      if (sent.max_tokens === 300) {
        return envelope({
          category: 'shirt',
          section: 'tops',
          style: 'casual',
          color: 'white',
          material: 'cotton',
          description: 'White cotton shirt.',
          confidence: 0.9,
        });
      }
      return envelope({ items: [] });
    });

    const maxFrameResponse = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['A'.repeat(8_000_000)],
      })
    );
    expect(maxFrameResponse.status).toBe(200);
    expect(admission).toHaveBeenCalledTimes(1);

    const classifyResponse = await handler(
      makeRequest({
        operation: 'classify',
        image: 'AA==',
      })
    );
    expect(classifyResponse.status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  test('converts VLM 0..1000 bbox_xyxy and xyxy-in-bbox cleanly to tight 0..1 [x, y, w, h]', async () => {
    const { handler } = load(async () =>
      envelope({
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'lavender shirt',
            color: 'purple',
            bbox_xyxy: [508, 132, 710, 532],
            confidence: 0.94,
          },
          {
            category: 'sweater',
            section: 'tops',
            specificType: 'beige sweater',
            color: 'beige',
            bbox: [735, 132, 941, 602],
            confidence: 0.91,
          },
        ],
      })
    );

    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA=='],
      })
    );
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.frames[0].items[0].bbox).toEqual([0.508, 0.132, 0.202, 0.4]);
    expect(body.frames[0].items[1].bbox).toEqual([0.735, 0.132, 0.206, 0.47]);
  });

  test('rejects batch whose total decoded bytes exceed 24MB before enforceRateLimit', async () => {
    const { handler, admission, fetchMock } = load(async () => envelope({ items: [] }));
    // 5 frames * 7_000_000 base64 chars (~5.25MB each => ~26.25MB total > 24MB cap)
    const oversizedFrame = 'A'.repeat(7_000_000);
    const response = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: [oversizedFrame, oversizedFrame, oversizedFrame, oversizedFrame, oversizedFrame],
      })
    );
    expect(response.status).toBe(400);
    expect(admission).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test('recovers bare JSON arrays, single garment objects, truncated max_tokens JSON, trailing commas, array content, swapped xyxy, and string confidence', async () => {
    const cases = [
      // Bare JSON array with trailing comma
      '[{"category":"shirt","section":"tops","color":"white","bbox_xyxy":[700,600,200,100],"confidence":"0.91"},]',
      // Single garment object
      '{"category":"jeans","section":"bottoms","color":"blue","bbox":[0.1,0.2,0.3,0.6],"confidence":0.87}',
      // Prose containing braces before fenced json block
      'Detected garments {summary}:\n```json\n{"items":[{"category":"coat","section":"outerwear","color":"beige","bbox":[0.2,0.1,0.4,0.7],"confidence":0.9}]}\n```',
    ];

    for (const rawContent of cases) {
      const { handler } = load(async () => envelope(rawContent));
      const response = await handler(
        makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['AA=='] })
      );
      expect(response.status).toBe(200);
      const body = await response.json();
      expect(body.frames[0].items).toHaveLength(1);
    }

    // Truncated JSON cut off mid 3rd item (e.g. max_tokens reached on dense closet) must preserve ALL prior complete items (1..N)
    const truncatedMulti =
      '{"items":[{"category":"blazer","section":"outerwear","color":"navy","bbox":[0.05,0.1,0.25,0.6],"confidence":0.93},{"category":"pants","section":"bottoms","color":"beige","bbox":[0.35,0.15,0.25,0.65],"confidence":0.89},{"category":"sweater","section":"tops","descrip';
    const { handler: truncatedHandler } = load(async () => envelope(truncatedMulti));
    const truncatedRes = await truncatedHandler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['AA=='] })
    );
    expect(truncatedRes.status).toBe(200);
    const truncatedBody = await truncatedRes.json();
    expect(truncatedBody.frames[0].items).toHaveLength(2);
    expect(truncatedBody.frames[0].items.map((item) => item.category)).toEqual(['blazer', 'pants']);

    // Verify swapped xyxy and string confidence specifically
    const { handler: swappedHandler } = load(async () => envelope(cases[0]));
    const swappedRes = await swappedHandler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['AA=='] })
    );
    const swappedBody = await swappedRes.json();
    expect(swappedBody.frames[0].items[0]).toMatchObject({
      category: 'shirt',
      confidence: 0.91,
      bbox: [0.2, 0.1, 0.5, 0.5],
    });

    // Verify OpenAI structured array message.content
    const { handler: arrayContentHandler } = load(
      async () =>
        new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: [
                    {
                      type: 'text',
                      text: '{"items":[{"category":"boots","section":"shoes","color":"brown","bbox":[0.2,0.5,0.3,0.4],"confidence":0.88}]}',
                    },
                  ],
                },
              },
            ],
          })
        )
    );
    const arrayRes = await arrayContentHandler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['AA=='] })
    );
    expect(arrayRes.status).toBe(200);
    const arrayBody = await arrayRes.json();
    expect(arrayBody.frames[0].items[0]).toMatchObject({ category: 'boots', section: 'shoes' });
  });

  test('retries once on transient NVIDIA 502/503/504 gateway errors and succeeds on second attempt', async () => {
    let attempts = 0;
    const { handler, fetchMock } = load(async () => {
      attempts += 1;
      if (attempts === 1) return new Response('Bad Gateway', { status: 502 });
      return envelope({
        items: [
          {
            category: 'shirt',
            section: 'tops',
            color: 'white',
            bbox: [0.1, 0.1, 0.3, 0.5],
            confidence: 0.9,
          },
        ],
      });
    });

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['AA=='] })
    );
    expect(response.status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const body = await response.json();
    expect(body.frames[0].items).toHaveLength(1);
  });

  test('downscales large >640px garment crops and normalizes data:image/jpg fallback prefix', async () => {
    // 1000x800 frame with a large garment covering [0.05..0.95, 0.05..0.95] -> ~900x720 crop -> downscaled to <=640px max edge
    const largeFrame = makeJpegDataUrl(1000, 800, (x, y) =>
      x > 50 && x < 950 && y > 40 && y < 760 ? [40, 80, 160] : [245, 245, 245]
    );
    const { handler } = load(async () =>
      envelope({
        items: [
          {
            category: 'coat',
            section: 'outerwear',
            color: 'blue',
            bbox: [0.05, 0.05, 0.9, 0.9],
            confidence: 0.94,
          },
        ],
      })
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: [largeFrame] })
    );
    expect(response.status).toBe(200);
    const body = await response.json();
    const crop = decodeDataUrl(body.frames[0].items[0].cropDataUrl);
    expect(Math.max(crop.width, crop.height)).toBeLessThanOrEqual(640);
    expect(crop.width).toBe(640);
    expect(crop.height).toBeGreaterThan(480);

    // Non-decodable data:image/jpg frame falls back with normalized data:image/jpeg prefix
    const fallbackRes = await handler(
      makeRequest({
        operation: 'digitize_wardrobe_frames',
        frames: ['data:image/jpg;base64,AA=='],
      })
    );
    expect(fallbackRes.status).toBe(200);
    const fallbackBody = await fallbackRes.json();
    expect(fallbackBody.frames[0].items[0].cropDataUrl).toBe('data:image/jpeg;base64,AA==');
  });

  test('fails over immediately to OpenRouter on NVIDIA 503 screening outage', async () => {
    const calledUrls = [];
    const { handler } = load(
      async (url, init) => {
        calledUrls.push(String(url));
        if (String(url).includes('nvidia.com')) {
          return new Response(
            JSON.stringify({ error: { message: 'content safety screening is temporarily unavailable' } }),
            { status: 503 }
          );
        }
        expect(String(url)).toContain('openrouter.ai');
        expect(init.headers.Authorization).toBe('Bearer sk-or-v1-test-0123456789abcdef');
        const body = JSON.parse(init.body);
        expect(body.model).toBe('qwen/qwen4-35b-a3b');
        return envelope({
          items: [
            { category: 'shirt', section: 'tops', color: 'white', bbox: [0.1, 0.1, 0.3, 0.5], confidence: 0.92 },
          ],
        });
      },
      null,
      { config: { openrouter_api_key: 'sk-or-v1-test-0123456789abcdef', gemini_api_key: null, gemini_token: null } }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,AA=='] })
    );
    expect(response.status).toBe(200);
    // Skipped retry and secondary NVIDIA model on shared screening outage
    expect(calledUrls).toHaveLength(2);
    expect(calledUrls[0]).toContain('nvidia.com');
    expect(calledUrls[1]).toContain('openrouter.ai');
    const body = await response.json();
    expect(body.frames[0].items[0]).toMatchObject({ category: 'shirt', color: 'white' });
  });

  test('fails over to Google Gemini REST API when OpenRouter is absent and NVIDIA returns 503', async () => {
    const calledUrls = [];
    const { handler } = load(
      async (url, init) => {
        calledUrls.push(String(url));
        if (String(url).includes('nvidia.com')) {
          return new Response(
            JSON.stringify({ error: { message: 'content safety screening is temporarily unavailable' } }),
            { status: 503 }
          );
        }
        expect(String(url)).toContain('generativelanguage.googleapis.com');
        expect(init.headers['x-goog-api-key']).toBe('AIzaSyTestFallbackKey0123456789');
        const payload = JSON.parse(init.body);
        expect(payload.generationConfig.thinkingConfig).toEqual({ thinkingBudget: 0 });
        const imagePart = payload.contents[2].parts.find((p) => p.inlineData);
        expect(imagePart.inlineData.mimeType).toBe('image/jpeg');
        expect(imagePart.inlineData.data).toBe('AA==');
        return new Response(
          JSON.stringify({
            candidates: [
              {
                content: {
                  parts: [
                    {
                      text: '{"items":[{"category":"jacket","section":"outerwear","color":"navy","bbox":[0.2,0.1,0.4,0.7],"confidence":0.9}]}',
                    },
                  ],
                },
              },
            ],
          }),
          { status: 200 }
        );
      },
      null,
      { config: { openrouter_api_key: null, gemini_api_key: 'AIzaSyTestFallbackKey0123456789', gemini_token: null } }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['data:image/jpg;base64,AA=='] })
    );
    expect(response.status).toBe(200);
    expect(calledUrls).toHaveLength(2);
    const body = await response.json();
    expect(body.frames[0].items[0]).toMatchObject({ category: 'jacket', section: 'outerwear', color: 'navy' });
  });

  test('fails honestly with 503 when NVIDIA returns 503 screening outage and no fallback key exists', async () => {
    const calledUrls = [];
    const { handler } = load(
      async (url) => {
        calledUrls.push(String(url));
        return new Response(
          JSON.stringify({ error: { message: 'content safety screening is temporarily unavailable' } }),
          { status: 503 }
        );
      },
      null,
      { config: { openrouter_api_key: null, gemini_api_key: null, gemini_token: null } }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['AA=='] })
    );
    expect(response.status).toBe(503);
    expect(calledUrls).toHaveLength(1);
    const body = await response.json();
    expect(body.error).toBe('ai_classification_unavailable');
  });

  test('fails over to Cloudflare Workers AI direct REST on NVIDIA 503 screening outage', async () => {
    const calledUrls = [];
    const accountId = '0123456789abcdef0123456789abcdef';
    const { handler } = load(
      async (url, init) => {
        calledUrls.push(String(url));
        if (String(url).includes('nvidia.com')) {
          return new Response(
            JSON.stringify({ error: { message: 'content safety screening is temporarily unavailable' } }),
            { status: 503 }
          );
        }
        expect(String(url)).toBe(`https://api.cloudflare.com/client/v4/accounts/${accountId}/ai/v1/chat/completions`);
        expect(init.headers.Authorization).toBe('Bearer cf-test-api-token-0123456789abcdef');
        const body = JSON.parse(init.body);
        expect(body.model).toBe('@cf/mistralai/mistral-small-3.1-24b-instruct');
        return envelope({
          items: [
            { category: 'blazer', section: 'outerwear', color: 'navy', bbox: [0.1, 0.1, 0.4, 0.6], confidence: 0.93 },
          ],
        });
      },
      null,
      {
        env: { VISION_PRIMARY_PROVIDER: '' },
        config: {
          cloudflare_account_id: accountId,
          cloudflare_api_token: 'cf-test-api-token-0123456789abcdef',
        },
      }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,AA=='] })
    );
    expect(response.status).toBe(200);
    expect(calledUrls).toHaveLength(2);
    const body = await response.json();
    expect(body.frames[0].items[0]).toMatchObject({ category: 'blazer', section: 'outerwear', color: 'navy' });
  });

  test('falls back across Cloudflare Workers AI models when primary CF model fails', async () => {
    const calledModels = [];
    const accountId = 'fedcba9876543210fedcba9876543210';
    const { handler } = load(
      async (url, init) => {
        if (String(url).includes('nvidia.com')) {
          return new Response(
            JSON.stringify({ error: { message: 'content safety screening is temporarily unavailable' } }),
            { status: 503 }
          );
        }
        const body = JSON.parse(init.body);
        calledModels.push(body.model);
        if (body.model === '@cf/mistralai/mistral-small-3.1-24b-instruct') {
          return new Response('temporary error', { status: 500 });
        }
        return envelope({
          items: [
            { category: 'sweater', section: 'tops', color: 'beige', bbox: [0.2, 0.1, 0.4, 0.5], confidence: 0.9 },
          ],
        });
      },
      null,
      {
        env: { VISION_PRIMARY_PROVIDER: '' },
        config: {
          cloudflare_account_id: accountId,
          cloudflare_api_token: 'cf-test-api-token-0123456789abcdef',
        },
      }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,AA=='] })
    );
    expect(response.status).toBe(200);
    expect(calledModels).toEqual([
      '@cf/mistralai/mistral-small-3.1-24b-instruct',
      '@cf/meta/llama-4-scout-17b-16e-instruct',
    ]);
    const body = await response.json();
    expect(body.frames[0].items[0]).toMatchObject({ category: 'sweater', color: 'beige' });
  });

  test('supports Cloudflare AI proxy mode and VISION_PRIMARY_PROVIDER=cloudflare without hitting NVIDIA', async () => {
    const calledUrls = [];
    const { handler } = load(
      async (url, init) => {
        calledUrls.push(String(url));
        expect(String(url)).toBe('https://ai-proxy.example.workers.dev/');
        expect(init.headers['x-proxy-secret']).toBe('cf-proxy-secret-0123456789abcdef');
        return new Response(
          JSON.stringify({
            success: true,
            result: {
              response: JSON.stringify({
                items: [
                  { category: 'pants', section: 'bottoms', color: 'black', bbox: [0.2, 0.3, 0.3, 0.6], confidence: 0.89 },
                ],
              }),
            },
          }),
          { status: 200 }
        );
      },
      null,
      {
        env: { VISION_PRIMARY_PROVIDER: 'cloudflare' },
        config: {
          cloudflare_ai_proxy_url: 'https://ai-proxy.example.workers.dev',
          cloudflare_ai_proxy_secret: 'cf-proxy-secret-0123456789abcdef',
        },
      }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,AA=='] })
    );
    expect(response.status).toBe(200);
    expect(calledUrls).toEqual(['https://ai-proxy.example.workers.dev/']);
    const body = await response.json();
    expect(body.frames[0].items[0]).toMatchObject({ category: 'pants', section: 'bottoms', color: 'black' });
  });

  test('fails over cleanly when NVIDIA returns malformed JSON', async () => {
    const calledUrls = [];
    const accountId = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const { handler } = load(
      async (url) => {
        calledUrls.push(String(url));
        if (String(url).includes('nvidia.com')) {
          return envelope('not valid json at all');
        }
        return envelope({
          items: [
            { category: 'shirt', section: 'tops', color: 'white', bbox: [0.15, 0.15, 0.35, 0.55], confidence: 0.91 },
          ],
        });
      },
      null,
      {
        env: { VISION_PRIMARY_PROVIDER: '' },
        config: {
          cloudflare_account_id: accountId,
          cloudflare_api_token: 'cf-test-api-token-0123456789abcdef',
        },
      }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,AA=='] })
    );
    expect(response.status).toBe(200);
    expect(calledUrls.some((u) => u.includes('api.cloudflare.com'))).toBe(true);
    const body = await response.json();
    expect(body.frames[0].items[0]).toMatchObject({ category: 'shirt', color: 'white' });
  });

  test('parses pre-parsed Workers AI result.response objects and routes via app_config.vision_primary_provider=cloudflare', async () => {
    const calledUrls = [];
    const { handler } = load(
      async (url) => {
        calledUrls.push(String(url));
        return new Response(
          JSON.stringify({
            success: true,
            result: {
              response: {
                items: [
                  { category: 'loafers', section: 'shoes', color: 'brown', bbox: [0.2, 0.7, 0.3, 0.2], confidence: 0.92 },
                ],
              },
            },
          }),
          { status: 200 }
        );
      },
      null,
      {
        env: { VISION_PRIMARY_PROVIDER: '' },
        config: {
          vision_primary_provider: 'cloudflare',
          cloudflare_ai_proxy_url: 'https://ai-proxy.example.workers.dev',
          cloudflare_ai_proxy_secret: 'cf-proxy-secret-0123456789abcdef',
        },
      }
    );

    const response = await handler(
      makeRequest({ operation: 'digitize_wardrobe_frames', frames: ['data:image/jpeg;base64,AA=='] })
    );
    expect(response.status).toBe(200);
    expect(calledUrls).toEqual(['https://ai-proxy.example.workers.dev/']);
    const body = await response.json();
    expect(body.frames[0].items[0]).toMatchObject({ category: 'shoes', section: 'shoes', color: 'brown' });
  });
});
