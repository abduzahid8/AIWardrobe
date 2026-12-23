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
const SECRET_VERCEL = 'vercel-enhance-secret-0123456789abcdef';
const VERCEL_URL = 'https://enhance.example.vercel.app/api/enhance-photo';

async function verifyVercelHmacHeaders(secret, bodyBytes, headers) {
  const timestamp = headers['x-enhance-timestamp'];
  const nonce = headers['x-enhance-nonce'];
  const signature = headers['x-enhance-signature'];
  if (!timestamp || !nonce || !signature) return false;
  const digest = await crypto.subtle.digest('SHA-256', new Uint8Array(bodyBytes));
  const bodyHash = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  const key = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['verify']
  );
  const sigBytes = new Uint8Array(signature.match(/.{2}/g).map((h) => parseInt(h, 16)));
  return crypto.subtle.verify(
    'HMAC',
    key,
    sigBytes,
    new TextEncoder().encode(`${timestamp}\n${nonce}\n${bodyHash}`)
  );
}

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

function makePngHeaderBuffer(
  width,
  height,
  { interlace = 0, colorType = 2, ihdrLength = 13, chunkType = 'IHDR', totalLength = 33 } = {}
) {
  const buf = Buffer.alloc(Math.max(totalLength, 33));
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  buf.writeUInt32BE(ihdrLength, 8);
  buf.write(chunkType, 12, 4, 'ascii');
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  buf[24] = 8; // bit depth
  buf[25] = colorType;
  buf[26] = 0; // compression
  buf[27] = 0; // filter
  buf[28] = interlace;
  return totalLength < 33 ? buf.subarray(0, totalLength) : buf;
}

function makeJpegHeaderBuffer(
  width,
  height,
  { sofMarker = 0xc0, includeApp0 = true, extraSegments = [], includeEoi = true } = {}
) {
  const chunks = [Buffer.from([0xff, 0xd8])];
  if (includeApp0) {
    const app0 = Buffer.alloc(18);
    app0[0] = 0xff;
    app0[1] = 0xe0;
    app0.writeUInt16BE(16, 2);
    app0.write('JFIF\0', 4, 5, 'ascii');
    chunks.push(app0);
  }
  for (const seg of extraSegments) {
    chunks.push(seg);
  }
  const sof = Buffer.alloc(19);
  sof[0] = 0xff;
  sof[1] = sofMarker;
  sof.writeUInt16BE(17, 2);
  sof[4] = 8; // precision
  sof.writeUInt16BE(height, 5);
  sof.writeUInt16BE(width, 7);
  sof[9] = 3; // components
  chunks.push(sof);
  if (includeEoi) {
    chunks.push(Buffer.from([0xff, 0xd9]));
  }
  return Buffer.concat(chunks);
}

function makeWebpVp8Buffer(width, height) {
  const buf = Buffer.alloc(30);
  buf.write('RIFF', 0, 4, 'ascii');
  buf.writeUInt32LE(22, 4);
  buf.write('WEBP', 8, 4, 'ascii');
  buf.write('VP8 ', 12, 4, 'ascii');
  buf.writeUInt32LE(10, 16);
  buf[23] = 0x9d;
  buf[24] = 0x01;
  buf[25] = 0x2a;
  buf.writeUInt16LE(width & 0x3fff, 26);
  buf.writeUInt16LE(height & 0x3fff, 28);
  return buf;
}

function makeWebpVp8lBuffer(width, height) {
  const buf = Buffer.alloc(25);
  buf.write('RIFF', 0, 4, 'ascii');
  buf.writeUInt32LE(17, 4);
  buf.write('WEBP', 8, 4, 'ascii');
  buf.write('VP8L', 12, 4, 'ascii');
  buf.writeUInt32LE(5, 16);
  buf[20] = 0x2f;
  const bits = (((width - 1) & 0x3fff) | (((height - 1) & 0x3fff) << 14)) >>> 0;
  buf.writeUInt32LE(bits, 21);
  return buf;
}

function makeWebpVp8xBuffer(width, height) {
  const buf = Buffer.alloc(30);
  buf.write('RIFF', 0, 4, 'ascii');
  buf.writeUInt32LE(22, 4);
  buf.write('WEBP', 8, 4, 'ascii');
  buf.write('VP8X', 12, 4, 'ascii');
  buf.writeUInt32LE(10, 16);
  const wMinus1 = width - 1;
  const hMinus1 = height - 1;
  buf[24] = wMinus1 & 0xff;
  buf[25] = (wMinus1 >> 8) & 0xff;
  buf[26] = (wMinus1 >> 16) & 0xff;
  buf[27] = hMinus1 & 0xff;
  buf[28] = (hMinus1 >> 8) & 0xff;
  buf[29] = (hMinus1 >> 16) & 0xff;
  return buf;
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

afterEach(() => {
  jest.restoreAllMocks();
});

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
    ['webp input rejected', { operation: 'enhance_photo', image: makeWebpVp8lBuffer(100, 100).toString('base64') }],
    ['webp data URI rejected', { operation: 'enhance_photo', image: `data:image/webp;base64,${makeWebpVp8lBuffer(100, 100).toString('base64')}` }],
    ['truncated png (< 33 bytes)', { operation: 'enhance_photo', image: makePngHeaderBuffer(100, 100, { totalLength: 24 }).toString('base64') }],
    ['corrupt png IHDR type', { operation: 'enhance_photo', image: makePngHeaderBuffer(100, 100, { chunkType: 'JUNK' }).toString('base64') }],
    ['corrupt png IHDR length', { operation: 'enhance_photo', image: makePngHeaderBuffer(100, 100, { ihdrLength: 10 }).toString('base64') }],
    ['zero-dimension png', { operation: 'enhance_photo', image: makePngHeaderBuffer(0, 100).toString('base64') }],
    ['interlaced png', { operation: 'enhance_photo', image: makePngHeaderBuffer(100, 100, { interlace: 1 }).toString('base64') }],
    ['>25MP png', { operation: 'enhance_photo', image: makePngHeaderBuffer(6000, 5000).toString('base64') }],
    ['truncated jpeg segment', { operation: 'enhance_photo', image: Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46]).toString('base64') }],
    ['jpeg missing SOF before EOI', { operation: 'enhance_photo', image: Buffer.from([0xff, 0xd8, 0xff, 0xd9]).toString('base64') }],
    ['jpeg missing SOF before SOS', { operation: 'enhance_photo', image: Buffer.from([0xff, 0xd8, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00]).toString('base64') }],
    ['zero-dimension jpeg', { operation: 'enhance_photo', image: makeJpegHeaderBuffer(0, 100).toString('base64') }],
    ['>25MP jpeg', { operation: 'enhance_photo', image: makeJpegHeaderBuffer(6000, 5000).toString('base64') }],
    [
      'jpeg with embedded EXIF thumbnail before >25MP SOF',
      {
        operation: 'enhance_photo',
        image: makeJpegHeaderBuffer(6000, 5000, {
          extraSegments: [
            (() => {
              // APP1 segment wrapping a small 16x16 JPEG thumbnail header; parser must jump past APP1.
              const inner = makeJpegHeaderBuffer(16, 16);
              const app1 = Buffer.alloc(4 + inner.length);
              app1[0] = 0xff;
              app1[1] = 0xe1;
              app1.writeUInt16BE(2 + inner.length, 2);
              inner.copy(app1, 4);
              return app1;
            })(),
          ],
        }).toString('base64'),
      },
    ],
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

  test('valid 12MP JPEG and PNG inputs pass header-only validation without full-pixel decode', async () => {
    const jpegDecodeSpy = jest.spyOn(jpeg, 'decode');
    const pngReadSpy = jest.spyOn(PNG.sync, 'read');

    const { handler, admission, fetchMock } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      fetchImpl: async () => geminiOk(studioPng()),
    });

    const largeJpegRes = await handler(
      request({
        operation: 'enhance_photo',
        image: makeJpegHeaderBuffer(4000, 3000, { sofMarker: 0xc2 }).toString('base64'),
      })
    );
    expect(largeJpegRes.status).toBe(200);
    expect(jpegDecodeSpy).not.toHaveBeenCalled();

    const largePngRes = await handler(
      request({
        operation: 'enhance_photo',
        image: makePngHeaderBuffer(4000, 3000).toString('base64'),
      })
    );
    expect(largePngRes.status).toBe(200);
    expect(admission).toHaveBeenCalledTimes(2);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    // Only the 40x40 provider studioPng() was decoded in postProcessStudioWhite, never the 12MP input.
    expect(pngReadSpy).toHaveBeenCalledTimes(2);
    expect(jpegDecodeSpy).not.toHaveBeenCalled();
  });
});

describe('enhance_photo via Gemini', () => {
  test('primary success snaps the border backdrop to #FFFFFF and keeps interior fabric', async () => {
    const { handler, fetchMock, admission, configReads } = load({
      env: {
        GEMINI_API_KEY: SECRET_GEMINI,
        VERCEL_ENHANCE_URL: VERCEL_URL,
        VERCEL_ENHANCE_SECRET: SECRET_VERCEL,
        REPLICATE_API_TOKEN: SECRET_REPLICATE,
      },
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
    expect(prompt).toMatch(/armchairs/i);
    expect(prompt).toMatch(/floors/i);
    expect(prompt).toMatch(/walls/i);
    expect(prompt).toMatch(/hangers/i);
    expect(prompt).toMatch(/tags/i);
    expect(prompt).toMatch(/cast shadows/i);
    expect(prompt).toMatch(/wrinkles/i);
    expect(prompt).toMatch(/logos/i);
  });

  test('falls back from gemini-2.5-flash-image (404) to gemini-3.1-flash-image-preview (200) and logs only { model, status }', async () => {
    const calledModels = [];
    const { handler, logs } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI, GEMINI_IMAGE_EDIT_MODEL: '   ' },
      fetchImpl: async (url) => {
        const model = String(url).match(/\/models\/([^:]+):generateContent/)?.[1];
        calledModels.push(model);
        if (model === 'gemini-2.5-flash-image') {
          return new Response(`upstream-secret-detail ${SECRET_GEMINI}`, { status: 404 });
        }
        return geminiOk(studioPng());
      },
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64(), outputFormat: 'png' }));
    const body = await response.json();
    expect(response.status).toBe(200);
    expect(body.provider).toBe('gemini');
    expect(calledModels).toEqual(['gemini-2.5-flash-image', 'gemini-3.1-flash-image-preview']);
    expect(logs).toEqual([
      ['Gemini enhance failed:', { model: 'gemini-2.5-flash-image', status: 404 }],
    ]);
    expect(JSON.stringify(logs)).not.toContain(SECRET_GEMINI);
    expect(JSON.stringify(logs)).not.toContain('upstream-secret-detail');
  });

  test('deduplicates configured GEMINI_IMAGE_EDIT_MODEL and falls back when first returns no inline image', async () => {
    const calledModels = [];
    const { handler, logs } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI, GEMINI_IMAGE_EDIT_MODEL: 'gemini-2.5-flash-image' },
      fetchImpl: async (url) => {
        const model = String(url).match(/\/models\/([^:]+):generateContent/)?.[1];
        calledModels.push(model);
        if (model === 'gemini-2.5-flash-image') {
          return new Response(JSON.stringify({ candidates: [{ content: { parts: [{ text: 'no image' }] } }] }), { status: 200 });
        }
        return geminiOk(studioPng());
      },
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(200);
    expect(calledModels).toEqual(['gemini-2.5-flash-image', 'gemini-3.1-flash-image-preview']);
    expect(logs).toEqual([
      ['Gemini enhance failed:', { model: 'gemini-2.5-flash-image', status: 'no_image' }],
    ]);
  });

  test('tries configured GEMINI_IMAGE_EDIT_MODEL before fallback chain and accepts PNG input', async () => {
    const calledModels = [];
    const { handler, logs } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI, GEMINI_IMAGE_EDIT_MODEL: 'gemini-custom-model' },
      fetchImpl: async (url) => {
        const model = String(url).match(/\/models\/([^:]+):generateContent/)?.[1];
        calledModels.push(model);
        if (model !== 'gemini-3.1-flash-image-preview') {
          return new Response(`upstream-secret-detail ${SECRET_GEMINI}`, { status: model === 'gemini-custom-model' ? 500 : 404 });
        }
        return geminiOk(studioPng());
      },
    });
    const response = await handler(request({ operation: 'enhance_photo', image: studioPng().toString('base64'), outputFormat: 'png' }));
    const body = await response.json();
    expect(response.status).toBe(200);
    expect(body.provider).toBe('gemini');
    expect(calledModels).toEqual(['gemini-custom-model', 'gemini-2.5-flash-image', 'gemini-3.1-flash-image-preview']);
    expect(logs).toEqual([
      ['Gemini enhance failed:', { model: 'gemini-custom-model', status: 500 }],
      ['Gemini enhance failed:', { model: 'gemini-2.5-flash-image', status: 404 }],
    ]);
    expect(JSON.stringify(logs)).not.toContain(SECRET_GEMINI);
    expect(JSON.stringify(logs)).not.toContain('upstream-secret-detail');
  });

  test('passes through Gemini image/webp (VP8, VP8L, and VP8X) with parsed dimensions', async () => {
    for (const [webpBuf, w, h] of [
      [makeWebpVp8Buffer(640, 480), 640, 480],
      [makeWebpVp8lBuffer(800, 1000), 800, 1000],
      [makeWebpVp8xBuffer(1200, 1600), 1200, 1600],
    ]) {
      const { handler } = load({
        env: { GEMINI_API_KEY: SECRET_GEMINI },
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              candidates: [
                {
                  content: {
                    parts: [{ inlineData: { mimeType: 'image/webp', data: webpBuf.toString('base64') } }],
                  },
                },
              ],
            }),
            { status: 200 }
          ),
      });
      const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
      const body = await response.json();
      expect(response.status).toBe(200);
      expect(body.provider).toBe('gemini');
      expect(body.mimeType).toBe('image/webp');
      expect(body.width).toBe(w);
      expect(body.height).toBe(h);
      expect(body.enhancedImageDataUrl).toBe(`data:image/webp;base64,${webpBuf.toString('base64')}`);
    }
  });

  test('passes through >4.5MP opaque provider JPEG and PNG without full-pixel decode', async () => {
    const jpegDecodeSpy = jest.spyOn(jpeg, 'decode');
    const pngReadSpy = jest.spyOn(PNG.sync, 'read');

    const largeProviderJpeg = makeJpegHeaderBuffer(2500, 2000);
    const largeProviderPng = makePngHeaderBuffer(2500, 2000, { colorType: 2 });

    for (const [buf, expectedMime] of [
      [largeProviderJpeg, 'image/jpeg'],
      [largeProviderPng, 'image/png'],
    ]) {
      const { handler } = load({
        env: { GEMINI_API_KEY: SECRET_GEMINI },
        fetchImpl: async () => geminiOk(buf),
      });
      const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
      const body = await response.json();
      expect(response.status).toBe(200);
      expect(body.mimeType).toBe(expectedMime);
      expect(body.width).toBe(2500);
      expect(body.height).toBe(2000);
      expect(body.enhancedImageDataUrl).toBe(`data:${expectedMime};base64,${buf.toString('base64')}`);
    }

    expect(jpegDecodeSpy).not.toHaveBeenCalled();
    expect(pngReadSpy).not.toHaveBeenCalled();
  });

  test('rejects >4.5MP provider output exceeding 10MB byte cap with 503', async () => {
    const oversizedHeaderJpeg = Buffer.concat([
      makeJpegHeaderBuffer(2500, 2000, { includeEoi: false }),
      Buffer.alloc(10 * 1024 * 1024),
    ]);
    const { handler } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      fetchImpl: async () => geminiOk(oversizedHeaderJpeg),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(503);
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
    expect(configReads.map((r) => r.key).sort()).toEqual([
      'gemini_api_key',
      'gemini_token',
      'replicate_token',
      'vercel_enhance_secret',
      'vercel_enhance_url',
    ]);
  });

  test('env GEMINI_API_KEY succeeds even when app_config has no replicate_token or gemini_token row', async () => {
    const { handler, configReads } = load({
      env: { GEMINI_API_KEY: SECRET_GEMINI },
      config: {},
      fetchImpl: async () => geminiOk(studioPng()),
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(200);
    expect(configReads.map((r) => r.key).sort()).toEqual([
      'replicate_token',
      'vercel_enhance_secret',
      'vercel_enhance_url',
    ]);
  });

  test('Gemini 30s timeout aborts stalled request and fails closed cleanly', async () => {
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
      await jest.advanceTimersByTimeAsync(30000);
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
    expect(configReads.length).toBe(5);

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

  test('Replicate download uses redirect: follow and accepts HTTPS CDN redirects', async () => {
    let downloadOptions = null;
    const { handler } = load({
      env: { REPLICATE_API_TOKEN: SECRET_REPLICATE },
      fetchImpl: async (url, options = {}) => {
        if (isReplicateCreate(url)) return succeeded();
        if (String(url).startsWith('https://replicate.delivery/')) {
          downloadOptions = options;
          const res = new Response(cutoutPng(), { status: 200 });
          Object.defineProperty(res, 'url', { value: 'https://pbxt.replicate.delivery/cdn/out.png' });
          return res;
        }
        return new Response('', { status: 404 });
      },
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64(), outputFormat: 'png' }));
    expect(response.status).toBe(200);
    expect(downloadOptions.redirect).toBe('follow');
  });

  test('Replicate download rejects redirect to non-HTTPS final response.url before reading bytes', async () => {
    let arrayBufferRead = false;
    const { handler } = load({
      env: { REPLICATE_API_TOKEN: SECRET_REPLICATE },
      fetchImpl: async (url) => {
        if (isReplicateCreate(url)) return succeeded();
        if (String(url).startsWith('https://replicate.delivery/')) {
          return {
            ok: true,
            status: 200,
            url: 'http://insecure.redirect.invalid/out.png',
            arrayBuffer: async () => {
              arrayBufferRead = true;
              return cutoutPng().buffer;
            },
          };
        }
        return new Response('', { status: 404 });
      },
    });
    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    expect(response.status).toBe(503);
    expect(arrayBufferRead).toBe(false);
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

describe('enhance_photo via vercel_studio provider', () => {
  test('calls vercel_studio with valid HMAC-SHA256 signature and passes through x-enhance-pure-white: 1 without re-encoding', async () => {
    const jpegDecodeSpy = jest.spyOn(jpeg, 'decode');
    const pngReadSpy = jest.spyOn(PNG.sync, 'read');
    const outJpeg = Buffer.from(inputJpegBase64(), 'base64');
    let capturedCall = null;

    const { handler, logs } = load({
      env: {
        VERCEL_ENHANCE_URL: VERCEL_URL,
        VERCEL_ENHANCE_SECRET: SECRET_VERCEL,
      },
      fetchImpl: async (url, options) => {
        capturedCall = { url, options };
        return new Response(outJpeg, {
          status: 200,
          headers: {
            'Content-Type': 'image/jpeg',
            'x-enhance-pure-white': '1',
          },
        });
      },
    });

    const inputB64 = inputJpegBase64();
    const response = await handler(
      request({ operation: 'enhance_photo', image: inputB64, dewrinkle: false, outputFormat: 'jpeg' })
    );
    const body = await response.json();

    expect(response.status).toBe(200);
    expect(body.provider).toBe('vercel_studio');
    expect(body.mimeType).toBe('image/jpeg');
    expect(body.width).toBe(SIZE);
    expect(body.height).toBe(SIZE);
    expect(body.dewrinkled).toBe(false);
    expect(body.enhancedImageDataUrl).toBe(`data:image/jpeg;base64,${outJpeg.toString('base64')}`);

    // Pure-white response skips Edge CPU decode/re-encode
    expect(jpegDecodeSpy).not.toHaveBeenCalled();
    expect(pngReadSpy).not.toHaveBeenCalled();

    expect(capturedCall.url).toBe(VERCEL_URL);
    expect(capturedCall.options.headers['Content-Type']).toBe('image/jpeg');
    expect(capturedCall.options.headers['x-enhance-dewrinkle']).toBe('false');
    expect(capturedCall.options.headers['x-enhance-format']).toBe('jpeg');
    expect(Buffer.from(capturedCall.options.body)).toEqual(Buffer.from(inputB64, 'base64'));
    expect(
      await verifyVercelHmacHeaders(SECRET_VERCEL, capturedCall.options.body, capturedCall.options.headers)
    ).toBe(true);
    expect(JSON.stringify(logs)).not.toContain(SECRET_VERCEL);
  });

  test('loads vercel_enhance_url and vercel_enhance_secret from app_config on Gemini failure', async () => {
    const outPng = studioPng();
    const calledUrls = [];
    const { handler, configReads, logs } = load({
      env: {},
      config: {
        gemini_api_key: SECRET_GEMINI,
        vercel_enhance_url: VERCEL_URL,
        vercel_enhance_secret: SECRET_VERCEL,
      },
      fetchImpl: async (url) => {
        calledUrls.push(String(url));
        if (isGemini(url)) {
          return new Response('gemini-unavailable', { status: 503 });
        }
        if (String(url) === VERCEL_URL) {
          return new Response(outPng, {
            status: 200,
            headers: {
              'Content-Type': 'image/png',
              'x-enhance-pure-white': '1',
            },
          });
        }
        return new Response('', { status: 404 });
      },
    });

    const response = await handler(
      request({ operation: 'enhance_photo', image: inputJpegBase64(), outputFormat: 'png' })
    );
    const body = await response.json();
    expect(response.status).toBe(200);
    expect(body.provider).toBe('vercel_studio');
    expect(body.mimeType).toBe('image/png');
    expect(calledUrls.some(isGemini)).toBe(true);
    expect(calledUrls).toContain(VERCEL_URL);
    expect(configReads.map((r) => r.key)).toEqual(
      expect.arrayContaining(['vercel_enhance_url', 'vercel_enhance_secret'])
    );
    expect(JSON.stringify(logs)).not.toContain(SECRET_VERCEL);
    expect(JSON.stringify(logs)).not.toContain(SECRET_GEMINI);
  });

  test('falls back from vercel_studio failure to Replicate', async () => {
    const { handler } = load({
      env: {
        VERCEL_ENHANCE_URL: VERCEL_URL,
        VERCEL_ENHANCE_SECRET: SECRET_VERCEL,
        REPLICATE_API_TOKEN: SECRET_REPLICATE,
      },
      fetchImpl: async (url) => {
        if (String(url) === VERCEL_URL) {
          return new Response('compute-error', { status: 502 });
        }
        if (isReplicateCreate(url)) {
          return new Response(
            JSON.stringify({ id: 'p1', status: 'succeeded', output: 'https://replicate.delivery/out.png' }),
            { status: 201 }
          );
        }
        if (String(url).startsWith('https://replicate.delivery/')) {
          return new Response(cutoutPng(), { status: 200 });
        }
        return new Response('', { status: 404 });
      },
    });

    const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
    const body = await response.json();
    expect(response.status).toBe(200);
    expect(body.provider).toBe('replicate');
  });

  test('rejects non-HTTPS vercel_enhance_url and short secret without calling fetch', async () => {
    for (const badEnv of [
      { VERCEL_ENHANCE_URL: 'http://insecure.vercel.app/api/enhance-photo', VERCEL_ENHANCE_SECRET: SECRET_VERCEL },
      { VERCEL_ENHANCE_URL: VERCEL_URL, VERCEL_ENHANCE_SECRET: 'too-short' },
    ]) {
      const { handler, fetchMock } = load({ env: badEnv, config: {} });
      const response = await handler(request({ operation: 'enhance_photo', image: inputJpegBase64() }));
      expect(response.status).toBe(503);
      expect(fetchMock).not.toHaveBeenCalled();
    }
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
  test.each(['classify', 'describe'])('%s reads only nvidia_token and vision_primary_provider (not replicate_token)', async (operation) => {
    const { handler, configReads } = load({
      env: {},
      config: { nvidia_token: 'nv-token', replicate_token: SECRET_REPLICATE },
      fetchImpl: async () => classifyOk(),
    });
    const response = await handler(request({ operation, image: 'AA==' }));
    expect(response.status).toBe(200);
    expect(configReads.map((r) => r.key)).toEqual(['nvidia_token', 'vision_primary_provider']);
    expect(configReads.map((r) => r.key)).not.toContain('replicate_token');
  });
  test('classify_frames reads only nvidia_token and vision_primary_provider (not replicate_token)', async () => {
    const { handler, configReads } = load({
      env: {},
      config: { nvidia_token: 'nv-token', replicate_token: SECRET_REPLICATE },
      fetchImpl: async () => classifyOk(),
    });
    const response = await handler(request({ operation: 'classify_frames', frames: ['AA==', 'BB=='] }));
    expect(response.status).toBe(200);
    expect(configReads.map((r) => r.key)).toEqual(['nvidia_token', 'vision_primary_provider']);
    expect(configReads.map((r) => r.key)).not.toContain('replicate_token');
  });
});

describe('ai-process B3 vision sub-timeouts, partial frames, and crop CPU budget', () => {
  test('hung Cloudflare primary aborts at 14s sub-timeout and hands off cleanly to NVIDIA', async () => {
    jest.useFakeTimers();
    try {
      const calledUrls = [];
      const { handler } = load({
        env: { VISION_PRIMARY_PROVIDER: 'cloudflare' },
        config: {
          nvidia_token: 'nv-token',
          cloudflare_ai_proxy_url: 'https://cf-proxy.example.workers.dev',
          cloudflare_ai_proxy_secret: 'cf-proxy-secret-0123456789abcdef',
        },
        fetchImpl: (url, options) => {
          calledUrls.push(String(url));
          if (String(url).includes('cf-proxy.example.workers.dev')) {
            return new Promise((_resolve, reject) => {
              options.signal.addEventListener('abort', () => reject(new Error('cf-aborted')), { once: true });
            });
          }
          return Promise.resolve(
            new Response(
              JSON.stringify({
                choices: [
                  {
                    message: {
                      content: JSON.stringify({
                        category: 'jacket',
                        section: 'outerwear',
                        style: 'casual',
                        color: 'navy',
                        material: 'wool',
                        description: 'Navy jacket.',
                      }),
                    },
                  },
                ],
              })
            )
          );
        },
      });

      const pending = handler(request({ operation: 'classify', image: 'AA==' }));
      await jest.advanceTimersByTimeAsync(14_100);
      const response = await pending;
      expect(response.status).toBe(200);
      const body = await response.json();
      expect(body.classification.category).toBe('jacket');
      expect(calledUrls[0]).toContain('cf-proxy.example.workers.dev');
      expect(calledUrls[1]).toContain('integrate.api.nvidia.com');
    } finally {
      jest.useRealTimers();
    }
  });

  test('hung NVIDIA primary aborts at 15s sub-timeout and hands off to OpenRouter fallback', async () => {
    jest.useFakeTimers();
    try {
      const calledUrls = [];
      const { handler } = load({
        env: {},
        config: {
          nvidia_token: 'nv-token',
          openrouter_api_key: 'sk-or-v1-test-0123456789abcdef',
        },
        fetchImpl: (url, options) => {
          calledUrls.push(String(url));
          if (String(url).includes('integrate.api.nvidia.com')) {
            return new Promise((_resolve, reject) => {
              options.signal.addEventListener('abort', () => reject(new Error('nv-aborted')), { once: true });
            });
          }
          return Promise.resolve(
            new Response(
              JSON.stringify({
                choices: [
                  {
                    message: {
                      content: JSON.stringify({
                        category: 'shirt',
                        section: 'tops',
                        style: 'casual',
                        color: 'white',
                        material: 'cotton',
                        description: 'White shirt.',
                      }),
                    },
                  },
                ],
              })
            )
          );
        },
      });

      const pending = handler(request({ operation: 'classify', image: 'AA==' }));
      // 15s NVIDIA primary + 12s NVIDIA secondary = 27s, well under 45s total budget
      await jest.advanceTimersByTimeAsync(27_500);
      const response = await pending;
      expect(response.status).toBe(200);
      const body = await response.json();
      expect(body.classification.category).toBe('shirt');
      expect(calledUrls.filter((u) => u.includes('nvidia.com'))).toHaveLength(2);
      expect(calledUrls.at(-1)).toContain('openrouter.ai');
    } finally {
      jest.useRealTimers();
    }
  });

  test('digitize_wardrobe_frames returns 200 partial on mixed per-frame failure and 503 only when all frames fail', async () => {
    let call = 0;
    const { handler } = load({
      env: {},
      config: { nvidia_token: 'nv-token' },
      fetchImpl: async () => {
        call += 1;
        if (call === 1) {
          return new Response(
            JSON.stringify({
              choices: [
                {
                  message: {
                    content: JSON.stringify({
                      items: [
                        {
                          category: 'shirt',
                          section: 'tops',
                          color: 'white',
                          bbox: [0.1, 0.1, 0.3, 0.5],
                          confidence: 0.9,
                        },
                      ],
                    }),
                  },
                },
              ],
            })
          );
        }
        return new Response('upstream error', { status: 500 });
      },
    });

    const partialRes = await handler(
      request({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA==', 'BB=='],
        timestampsMs: [100, 200],
      })
    );
    expect(partialRes.status).toBe(200);
    const partialBody = await partialRes.json();
    expect(partialBody).toMatchObject({
      success: true,
      partial: true,
      failedFrames: 1,
    });
    expect(partialBody.frames[0].items).toHaveLength(1);
    expect(partialBody.frames[1]).toEqual({
      frameIndex: 1,
      timestampMs: 200,
      items: [],
      failed: true,
      error: 'frame_analysis_failed',
    });

    const allFailRes = await handler(
      request({
        operation: 'digitize_wardrobe_frames',
        frames: ['AA==', 'BB=='],
      })
    );
    expect(allFailRes.status).toBe(503);
    expect(await allFailRes.json()).toEqual({
      success: false,
      classification: null,
      error: 'ai_classification_unavailable',
    });
  });

  test('digitize_wardrobe_frames sorts items by confidence desc and flags cropSkipped when 2500ms crop CPU budget is exceeded', async () => {
    const realNow = Date.now;
    const origEncode = jpeg.encode;
    const origDecode = jpeg.decode;
    let fakeTime = 1_000_000;
    const encodeSpy = jest.spyOn(jpeg, 'encode').mockImplementation((...args) => {
      // Simulate 1_500ms CPU cost per crop so item #1 (high confidence) crops, item #2 exceeds 2_500ms budget
      fakeTime += 1_500;
      return origEncode(...args);
    });
    const decodeSpy = jest.spyOn(jpeg, 'decode').mockImplementation((...args) => {
      fakeTime += 1_200;
      return origDecode(...args);
    });
    jest.spyOn(Date, 'now').mockImplementation(() => fakeTime);

    try {
      const frameJpeg = `data:image/jpeg;base64,${inputJpegBase64()}`;
      const { handler } = load({
        env: {},
        config: { nvidia_token: 'nv-token' },
        fetchImpl: async () =>
          new Response(
            JSON.stringify({
              choices: [
                {
                  message: {
                    content: JSON.stringify({
                      items: [
                        {
                          category: 'belt',
                          section: 'accessories',
                          color: 'black',
                          bbox: [0.1, 0.1, 0.3, 0.3],
                          confidence: 0.55,
                        },
                        {
                          category: 'coat',
                          section: 'outerwear',
                          color: 'navy',
                          bbox: [0.4, 0.1, 0.5, 0.8],
                          confidence: 0.96,
                        },
                      ],
                    }),
                  },
                },
              ],
            })
          ),
      });

      const res = await handler(
        request({
          operation: 'digitize_wardrobe_frames',
          frames: [frameJpeg],
        })
      );
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.cropBudgetExceeded).toBe(true);
      const items = body.frames[0].items;
      // Sorted by confidence descending: coat (0.96) cropped first, belt (0.55) skipped with metadata
      expect(items[0].category).toBe('coat');
      expect(items[0].cropSkipped).toBeUndefined();
      expect(items[0].cropDataUrl).not.toBe(frameJpeg);
      expect(items[1].category).toBe('belt');
      expect(items[1].cropSkipped).toBe(true);
      expect(items[1].cropFallbackReason).toBe('cpu_budget_exceeded');
      expect(items[1].cropDataUrl).toBe(frameJpeg);
    } finally {
      Date.now = realNow;
      encodeSpy.mockRestore();
      decodeSpy.mockRestore();
    }
  });
});
