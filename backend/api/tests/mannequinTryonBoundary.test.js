/**
 * Boundary, Adversarial, Concurrency & Regression Tests for Mannequin Try-On API
 */
import express from 'express';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { createMannequinTryonRouter } from '../routes/mannequinTryon.js';
import { clearDerivationCache } from '../services/mannequinDeriver.js';
import { clearRendererCaches } from '../services/mannequinRenderer.js';
import { getUserTier, requireTier, clearTierCache } from '../middleware/subscriptionGuard.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ASSETS_DIR = path.resolve(__dirname, '../../../assets/images');

async function makePersonPngBuffer({ width = 240, height = 360, tilt = 0 } = {}) {
  const cx = width / 2;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">
    <rect width="${width}" height="${height}" fill="#ECE9E2"/>
    <ellipse cx="${cx}" cy="40" rx="14" ry="18" fill="#D9A78A"/>
    <rect x="${cx - 8}" y="56" width="16" height="16" fill="#D9A78A"/>
    <polygon points="${cx - 12},72 ${cx - 38},${84 - tilt} ${cx - 24},154 ${cx + 24},154 ${cx + 38},${84 + tilt} ${cx + 12},72" fill="#2E4057"/>
    <polygon points="${cx - 24},154 ${cx - 30},196 ${cx - 24},320 ${cx - 5},320 ${cx},208 ${cx + 5},320 ${cx + 24},320 ${cx + 30},196 ${cx + 24},154" fill="#3A3A3C"/>
  </svg>`;
  return sharp(Buffer.from(svg)).png().toBuffer();
}

async function makeGarmentDataUri(filename) {
  const buf = await sharp(path.join(ASSETS_DIR, filename)).png().toBuffer();
  return `data:image/png;base64,${buf.toString('base64')}`;
}

async function makeBoxGarmentDataUri(w, h, fill) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}">
    <rect x="${Math.round(w * 0.15)}" y="${Math.round(h * 0.12)}" width="${Math.round(w * 0.7)}" height="${Math.round(h * 0.76)}" rx="6" fill="${fill}"/>
  </svg>`;
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return `data:image/png;base64,${buf.toString('base64')}`;
}

async function startServer(router) {
  const app = express();
  app.use(express.json({ limit: '20mb' }));
  app.use('/', router);
  const server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

function makeMockSupabase({ subRows = [], trialStartedAt = null } = {}) {
  return {
    from(table) {
      if (table === 'subscriptions') {
        return {
          select: () => ({
            eq: () => ({
              in: async () => ({ data: subRows, error: null }),
            }),
          }),
        };
      }
      if (table === 'profiles') {
        return {
          select: () => ({
            eq: () => ({
              maybeSingle: async () => ({
                data: trialStartedAt ? { trial_started_at: trialStartedAt } : null,
                error: null,
              }),
            }),
          }),
        };
      }
      throw new Error(`Unexpected table ${table}`);
    },
  };
}

describe('Mannequin Try-On API Boundary, Auth, SSRF & Concurrency Probes', () => {
  let srv;
  let mockClientFactory = () => makeMockSupabase({
    subRows: [{ tier: 'premium', status: 'active', end_date: null, trial_end_date: null }],
  });
  let fetchSpyCalls = [];
  let customFetchImpl = null;

  beforeAll(async () => {
    clearDerivationCache();
    clearRendererCaches();
    clearTierCache();

    const router = createMannequinTryonRouter({
      authenticateToken: (req, res, next) => {
        if (!req.headers.authorization) {
          return res.status(401).json({ error: 'Authentication required', code: 'NO_TOKEN' });
        }
        req.user = { id: req.headers['x-test-user'] || 'boundary-user-1' };
        next();
      },
      requireTier: (minTier) => requireTier(minTier, {
        getUserTier: (uid) => getUserTier(uid, mockClientFactory(uid)),
      }),
      dnsLookup: async (host) => {
        if (host === 'rebind.example.com') {
          return [{ address: '93.184.216.34', family: 4 }, { address: '10.0.0.25', family: 4 }];
        }
        return [{ address: '93.184.216.34', family: 4 }];
      },
      fetchImpl: async (url, opts) => {
        fetchSpyCalls.push(url);
        if (customFetchImpl) return customFetchImpl(url, opts);
        throw new Error(`Unexpected outbound fetch to ${url}`);
      },
    });
    srv = await startServer(router);
  });

  afterAll(async () => {
    await srv.close();
  });

  beforeEach(() => {
    fetchSpyCalls = [];
    customFetchImpl = null;
    mockClientFactory = () => makeMockSupabase({
      subRows: [{ tier: 'premium', status: 'active', end_date: null, trial_end_date: null }],
    });
  });

  test('enforces 401 unauthenticated across /api/mannequin/derive, /api/tryon/render, and /try-on', async () => {
    for (const [ep, body] of [
      ['/api/mannequin/derive', { photoBase64: 'data:image/png;base64,AAAA' }],
      ['/api/tryon/render', { mannequinSpec: {}, garments: [] }],
      ['/try-on', { human_image: 'data:image/png;base64,AAAA', garment_image: 'data:image/png;base64,AAAA' }],
    ]) {
      const res = await fetch(`${srv.baseUrl}${ep}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      expect(res.status).toBe(401);
    }
  });

  test('enforces 400 validation boundaries on derive, render (0 or 7 garments, invalid dims/slot), and legacy /try-on', async () => {
    const personBuf = await makePersonPngBuffer();
    const personUri = `data:image/png;base64,${personBuf.toString('base64')}`;
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'val-user' },
      body: JSON.stringify({ photoBase64: personUri }),
    });
    const { mannequinSpec } = await deriveRes.json();

    // Derive 400s
    for (const badBody of [
      { photoBase64: personUri, heightCm: 79 },
      { photoBase64: personUri, heightCm: 251 },
      { photoBase64: personUri, gender: 'alien' },
      { photoUrl: 'short' },
    ]) {
      const r = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'val-user' },
        body: JSON.stringify(badBody),
      });
      expect(r.status).toBe(400);
    }

    // Render 400s
    const g = { id: 'g1', slot: 'top', imageUri: personUri };
    for (const badBody of [
      { mannequinSpec, garments: [] },
      { mannequinSpec, garments: Array.from({ length: 7 }, (_, i) => ({ ...g, id: `g${i}` })) },
      { mannequinSpec, garments: [{ id: 'g1', slot: 'helmet', imageUri: personUri }] },
      { mannequinSpec, garments: [g], outputWidth: 255 },
      { mannequinSpec, garments: [g], outputHeight: 1366 },
      { mannequinSpec: { ...mannequinSpec, schemaVersion: 'v0' }, garments: [g] },
    ]) {
      const r = await fetch(`${srv.baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'val-user' },
        body: JSON.stringify(badBody),
      });
      expect(r.status).toBe(400);
    }

    // Legacy /try-on 400s
    const rLegacy = await fetch(`${srv.baseUrl}/try-on`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'val-user' },
      body: JSON.stringify({ human_image: personUri, garment_image: personUri, garment_type: 'invalid_slot' }),
    });
    expect(rLegacy.status).toBe(400);
  });

  test('enforces active 7-day trial (200) vs expired trial / free / cancelled-past (403 UPGRADE_REQUIRED)', async () => {
    const personBuf = await makePersonPngBuffer();
    const personUri = `data:image/png;base64,${personBuf.toString('base64')}`;
    const shirtUri = await makeGarmentDataUri('basic_white_tshirt.png');
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'trial-probe' },
      body: JSON.stringify({ photoBase64: personUri }),
    });
    const { mannequinSpec } = await deriveRes.json();

    const sevenDaysMs = 7 * 24 * 60 * 60 * 1000;

    // Active trial (6d 23h old) -> 200
    mockClientFactory = () => makeMockSupabase({
      subRows: [],
      trialStartedAt: new Date(Date.now() - (sevenDaysMs - 3600_000)).toISOString(),
    });
    const activeRes = await fetch(`${srv.baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'trial-active-u' },
      body: JSON.stringify({ mannequinSpec, garments: [{ id: 's1', slot: 'top', imageUri: shirtUri }] }),
    });
    expect(activeRes.status).toBe(200);

    // Expired trial (7d + 1m old) -> 403
    mockClientFactory = () => makeMockSupabase({
      subRows: [],
      trialStartedAt: new Date(Date.now() - (sevenDaysMs + 60_000)).toISOString(),
    });
    const expiredRes = await fetch(`${srv.baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'trial-exp-u' },
      body: JSON.stringify({ mannequinSpec, garments: [{ id: 's1', slot: 'top', imageUri: shirtUri }] }),
    });
    expect(expiredRes.status).toBe(403);
    expect((await expiredRes.json()).code).toBe('UPGRADE_REQUIRED');

    // Cancelled VIP still within end_date -> 200
    mockClientFactory = () => makeMockSupabase({
      subRows: [{ tier: 'vip', status: 'cancelled', end_date: new Date(Date.now() + 86400_000).toISOString() }],
    });
    const cancelledActiveRes = await fetch(`${srv.baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'vip-cancel-active' },
      body: JSON.stringify({ mannequinSpec, garments: [{ id: 's1', slot: 'top', imageUri: shirtUri }] }),
    });
    expect(cancelledActiveRes.status).toBe(200);

    // Cancelled VIP past end_date -> 403
    mockClientFactory = () => makeMockSupabase({
      subRows: [{ tier: 'vip', status: 'cancelled', end_date: new Date(Date.now() - 1000).toISOString() }],
    });
    const cancelledPastRes = await fetch(`${srv.baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'vip-cancel-past' },
      body: JSON.stringify({ mannequinSpec, garments: [{ id: 's1', slot: 'top', imageUri: shirtUri }] }),
    });
    expect(cancelledPastRes.status).toBe(403);
  });

  test('REGRESSION: truncated PNG/JPEG bodies return HTTP 422 invalid_photo/invalid_garment_image, never 500', async () => {
    const validPng = await makePersonPngBuffer({ width: 320, height: 480 });
    const validJpeg = await sharp(validPng).jpeg({ quality: 95 }).toBuffer();

    const truncPngUri = `data:image/png;base64,${validPng.subarray(0, Math.floor(validPng.length * 0.4)).toString('base64')}`;
    const truncJpegUri = `data:image/jpeg;base64,${validJpeg.subarray(0, Math.floor(validJpeg.length * 0.4)).toString('base64')}`;

    const resDerivePng = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'trunc-d-1' },
      body: JSON.stringify({ photoBase64: truncPngUri }),
    });
    expect(resDerivePng.status).toBe(422);

    const resDeriveJpeg = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'trunc-d-2' },
      body: JSON.stringify({ photoBase64: truncJpegUri }),
    });
    expect(resDeriveJpeg.status).toBe(422);

    const okDerive = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'trunc-ok' },
      body: JSON.stringify({ photoBase64: `data:image/png;base64,${validPng.toString('base64')}` }),
    });
    const { mannequinSpec } = await okDerive.json();

    const resRenderTrunc = await fetch(`${srv.baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'trunc-r-1' },
      body: JSON.stringify({
        mannequinSpec,
        garments: [{ id: 'bad-trunc', slot: 'top', imageUri: truncPngUri }],
      }),
    });
    expect(resRenderTrunc.status).toBe(422);
  });

  test('SSRF blocks redirect SSRF, mixed DNS, and REGRESSION trailing-dot / IPv4-translated IPv6 without outbound fetch', async () => {
    const personBuf = await makePersonPngBuffer();
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'ssrf-u' },
      body: JSON.stringify({ photoBase64: `data:image/png;base64,${personBuf.toString('base64')}` }),
    });
    const { mannequinSpec } = await deriveRes.json();

    // 1. 302 Redirect from public URL to cloud metadata
    customFetchImpl = async (url) => {
      if (url.startsWith('https://public-cdn.example.com/')) {
        return {
          status: 302,
          ok: false,
          headers: new Map([['location', 'https://169.254.169.254/latest/meta-data/']]),
        };
      }
      throw new Error('Must not follow redirect to metadata IP');
    };
    const rRedirect = await fetch(`${srv.baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'ssrf-u' },
      body: JSON.stringify({
        mannequinSpec,
        garments: [{ id: 'g-redir', slot: 'top', imageUri: 'https://public-cdn.example.com/item.png' }],
      }),
    });
    expect(rRedirect.status).toBe(422);
    expect(fetchSpyCalls).toEqual(['https://public-cdn.example.com/item.png']);

    // 2. Trailing-dot & IPv4-translated IPv6 must be blocked BEFORE fetchImpl is ever called
    fetchSpyCalls = [];
    customFetchImpl = null;
    for (const bypassUri of [
      'https://localhost./secret.png',
      'https://metadata.google.internal./secret.png',
      'https://[::ffff:0:127.0.0.1]/secret.png',
      'https://rebind.example.com/secret.png',
    ]) {
      const r = await fetch(`${srv.baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'ssrf-u2' },
        body: JSON.stringify({
          mannequinSpec,
          garments: [{ id: 'g-bypass', slot: 'top', imageUri: bypassUri }],
        }),
      });
      expect(r.status).toBe(422);
      expect(fetchSpyCalls).toHaveLength(0);
    }
  });

  test('supports legacy POST /try-on with raw base64 and enforces 429 rate limit after 10 renders/min', async () => {
    const personBuf = await makePersonPngBuffer();
    const shirtBuf = await sharp(path.join(ASSETS_DIR, 'basic_white_tshirt.png')).png().toBuffer();

    const legacyRes = await fetch(`${srv.baseUrl}/try-on`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'legacy-raw-u' },
      body: JSON.stringify({
        human_image: personBuf.toString('base64'),
        garment_image: shirtBuf.toString('base64'),
        garment_type: 'upper_body',
      }),
    });
    expect(legacyRes.status).toBe(200);
    const legacyBody = await legacyRes.json();
    expect(legacyBody.success).toBe(true);
    expect(legacyBody.methodUsed).toBe('mannequin_composite_v1');

    // Rate limit 10/min per user
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'rl-user' },
      body: JSON.stringify({ photoBase64: `data:image/png;base64,${personBuf.toString('base64')}` }),
    });
    const { mannequinSpec } = await deriveRes.json();
    const shirtUri = `data:image/png;base64,${shirtBuf.toString('base64')}`;

    const statuses = [];
    for (let i = 0; i < 11; i++) {
      const r = await fetch(`${srv.baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'rl-user' },
        body: JSON.stringify({ mannequinSpec, garments: [{ id: 'rl', slot: 'top', imageUri: shirtUri }] }),
      });
      statuses.push(r.status);
    }
    expect(statuses.slice(0, 10).every((s) => s === 200)).toBe(true);
    expect(statuses[10]).toBe(429);
  });

  test('handles 10 concurrent multi-garment POST /api/tryon/render requests without cache corruption', async () => {
    const personBuf = await makePersonPngBuffer({ tilt: 5 });
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': 'conc-derive' },
      body: JSON.stringify({ photoBase64: `data:image/png;base64,${personBuf.toString('base64')}` }),
    });
    const { mannequinSpec } = await deriveRes.json();

    const [topUri, layerUri, bottomUri, shoesUri, hatUri, bagUri] = await Promise.all([
      makeGarmentDataUri('basic_white_tshirt.png'),
      makeGarmentDataUri('basic_cardigan.png'),
      makeGarmentDataUri('basic_brown_pants.png'),
      makeGarmentDataUri('basic_brown_loafers.png'),
      makeBoxGarmentDataUri(140, 90, '#3C5078'),
      makeBoxGarmentDataUri(120, 150, '#8C5A32'),
    ]);

    const requests = Array.from({ length: 10 }, (_, idx) =>
      fetch(`${srv.baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok', 'x-test-user': `conc-u-${idx}` },
        body: JSON.stringify({
          mannequinSpec,
          garments: [
            { id: 's', slot: 'shoes', imageUri: shoesUri },
            { id: 'b', slot: 'bottom', imageUri: bottomUri },
            { id: 't', slot: 'top', tuckPolicy: idx % 2 === 0 ? 'tucked' : 'untucked', imageUri: topUri },
            { id: 'l', slot: 'layer', imageUri: layerUri },
            { id: 'h', name: 'hat', slot: 'accessory', imageUri: hatUri },
            { id: 'g', name: 'bag', slot: 'accessory', imageUri: bagUri },
          ],
        }),
      })
    );

    const responses = await Promise.all(requests);
    for (const res of responses) {
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.success).toBe(true);
      expect(body.placements).toHaveLength(6);
      expect(body.width).toBe(768);
      expect(body.height).toBe(1024);
      const outMeta = await sharp(Buffer.from(body.resultImage.split(',')[1], 'base64')).metadata();
      expect(outMeta.width).toBe(768);
      expect(outMeta.height).toBe(1024);
    }
  });
});
