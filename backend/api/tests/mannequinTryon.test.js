/**
 * Backend API ESM Tests — Mannequin Derivation, Multi-Item Try-On & Subscription Guard
 */
import express from 'express';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { jest } from '@jest/globals';
import sharp from 'sharp';
import { createMannequinTryonRouter } from '../routes/mannequinTryon.js';
import { clearDerivationCache } from '../services/mannequinDeriver.js';
import { clearRendererCaches } from '../services/mannequinRenderer.js';
import { getUserTier, requireTier, clearTierCache } from '../middleware/subscriptionGuard.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ASSETS_DIR = path.resolve(__dirname, '../../../assets/images');

async function makeSyntheticPersonDataUri({
  width = 240,
  height = 360,
  shoulderHalf = 36,
  waistHalf = 22,
  hipHalf = 30,
  skinHex = '#D9A78A',
  bgColor = '#ECE9E2',
  shirtColor = '#2E4057',
  pantsColor = '#3A3A3C',
  upperBodyOnly = false,
} = {}) {
  const cx = width / 2;
  const yTop = upperBodyOnly ? 30 : 24;
  const scaleH = upperBodyOnly ? 520 : 310;
  const headR = Math.round(scaleH * 0.055);
  const neckY = yTop + headR * 2 + 12;
  const shY = neckY + 12;
  const waistY = yTop + Math.round(scaleH * 0.40);
  const hipY = yTop + Math.round(scaleH * 0.51);
  const ankleY = yTop + Math.round(scaleH * 0.90);

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">
    <rect width="${width}" height="${height}" fill="${bgColor}"/>
    <!-- Head & Neck -->
    <ellipse cx="${cx}" cy="${yTop + headR}" rx="${Math.round(headR * 0.78)}" ry="${headR}" fill="${skinHex}"/>
    <rect x="${cx - 10}" y="${yTop + headR * 2 - 4}" width="20" height="22" fill="${skinHex}"/>
    <!-- Shirt / Torso -->
    <path d="M ${cx - 12} ${neckY}
      L ${cx - shoulderHalf} ${shY}
      L ${cx - shoulderHalf - 10} ${shY + 82}
      L ${cx - shoulderHalf + 6} ${shY + 84}
      L ${cx - waistHalf} ${waistY}
      L ${cx + waistHalf} ${waistY}
      L ${cx + shoulderHalf - 6} ${shY + 84}
      L ${cx + shoulderHalf + 10} ${shY + 82}
      L ${cx + shoulderHalf} ${shY}
      L ${cx + 12} ${neckY} Z" fill="${shirtColor}"/>
    <!-- Lower Body / Legs -->
    <path d="M ${cx - waistHalf} ${waistY}
      L ${cx - hipHalf} ${hipY}
      L ${cx - hipHalf + 8} ${ankleY}
      L ${cx - 5} ${ankleY}
      L ${cx} ${hipY + 14}
      L ${cx + 5} ${ankleY}
      L ${cx + hipHalf - 8} ${ankleY}
      L ${cx + hipHalf} ${hipY}
      L ${cx + waistHalf} ${waistY} Z" fill="${pantsColor}"/>
  </svg>`;

  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return `data:image/png;base64,${png.toString('base64')}`;
}

async function makeGarmentDataUri(filename) {
  const buf = await sharp(path.join(ASSETS_DIR, filename)).png().toBuffer();
  return `data:image/png;base64,${buf.toString('base64')}`;
}

async function startTestServer(router) {
  const app = express();
  app.use(express.json({ limit: '20mb' }));
  app.use('/', router);
  const server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  const baseUrl = `http://127.0.0.1:${addr.port}`;
  return {
    baseUrl,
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

describe('subscriptionGuard trial & tier resolution', () => {
  beforeEach(() => clearTierCache());

  test('resolves active 7-day trial on profiles.trial_started_at to premium', async () => {
    const twoDaysAgo = new Date(Date.now() - 2 * 24 * 60 * 60 * 1000).toISOString();
    const client = makeMockSupabase({ subRows: [], trialStartedAt: twoDaysAgo });
    const tier = await getUserTier('user-trial-active', client);
    expect(tier).toBe('premium');
  });

  test('resolves expired trial (>7 days) to free', async () => {
    const tenDaysAgo = new Date(Date.now() - 10 * 24 * 60 * 60 * 1000).toISOString();
    const client = makeMockSupabase({ subRows: [], trialStartedAt: tenDaysAgo });
    const tier = await getUserTier('user-trial-expired', client);
    expect(tier).toBe('free');
  });

  test('lite subscription stays lite and fails requireTier(premium)', async () => {
    const future = new Date(Date.now() + 86400_000).toISOString();
    const client = makeMockSupabase({
      subRows: [{ tier: 'lite', status: 'active', end_date: future, trial_end_date: null }],
    });
    const mw = requireTier('premium', { supabaseClient: client });
    const req = { user: { id: 'lite-user' } };
    let statusCode = null;
    let body = null;
    const res = {
      status(code) {
        statusCode = code;
        return this;
      },
      json(payload) {
        body = payload;
        return this;
      },
    };
    const next = jest.fn();
    await mw(req, res, next);
    expect(next).not.toHaveBeenCalled();
    expect(statusCode).toBe(403);
    expect(body.code).toBe('UPGRADE_REQUIRED');
    expect(body.currentTier).toBe('lite');
  });
});

describe('Mannequin & Try-On Express Routes', () => {
  let srv;
  let mockTier = 'premium';
  let authedUser = 'user-1';

  beforeAll(async () => {
    clearDerivationCache();
    clearRendererCaches();
    const router = createMannequinTryonRouter({
      authenticateToken: (req, res, next) => {
        if (!req.headers.authorization) {
          return res.status(401).json({ error: 'Authentication required', code: 'NO_TOKEN' });
        }
        req.user = { id: authedUser, email: 'test@example.com' };
        next();
      },
      requireTier: (minTier) => requireTier(minTier, {
        getUserTier: async () => mockTier,
      }),
      dnsLookup: async (host) => {
        if (host === 'private-alias.example.com') {
          return [{ address: '192.168.1.50', family: 4 }];
        }
        return [{ address: '93.184.216.34', family: 4 }];
      },
    });
    srv = await startTestServer(router);
  });

  afterAll(async () => {
    await srv.close();
  });

  beforeEach(() => {
    mockTier = 'premium';
    authedUser = 'user-1';
  });

  test('POST /api/mannequin/derive requires authentication (401)', async () => {
    const res = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ photoBase64: 'AAAA' }),
    });
    expect(res.status).toBe(401);
  });

  test('POST /api/mannequin/derive rejects missing photo (400) and corrupt image (422)', async () => {
    const res400 = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({}),
    });
    expect(res400.status).toBe(400);

    const res422 = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({ photoBase64: 'data:image/png;base64,bm90LWEtcG5nLWZpbGU=' }),
    });
    expect(res422.status).toBe(422);
  });

  test('POST /api/mannequin/derive derives spec and hits LRU cache on repeat', async () => {
    const photoBase64 = await makeSyntheticPersonDataUri({ shoulderHalf: 42, waistHalf: 24, hipHalf: 30 });
    const res1 = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({ photoBase64, heightCm: 178, gender: 'male' }),
    });
    expect(res1.status).toBe(200);
    const data1 = await res1.json();
    expect(data1.success).toBe(true);
    expect(data1.cached).toBe(false);
    expect(data1.mannequinSpec.schemaVersion).toBe('mannequin-spec/v1');
    expect(data1.mannequinSpec.estimatedMeasurementsCm.heightCm).toBe(178);

    const res2 = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({ photoBase64, heightCm: 178, gender: 'male' }),
    });
    const data2 = await res2.json();
    expect(res2.status).toBe(200);
    expect(data2.cached).toBe(true);
    expect(data2.mannequinSpec.id).toBe(data1.mannequinSpec.id);
  });

  test('POST /api/tryon/render enforces premium/trial tier (403 for free/lite)', async () => {
    const photoBase64 = await makeSyntheticPersonDataUri();
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({ photoBase64 }),
    });
    const { mannequinSpec } = await deriveRes.json();
    const shirtUri = await makeGarmentDataUri('basic_white_tshirt.png');

    for (const deniedTier of ['free', 'lite']) {
      mockTier = deniedTier;
      const res = await fetch(`${srv.baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
        body: JSON.stringify({
          mannequinSpec,
          garments: [{ id: 'g1', slot: 'top', imageUri: shirtUri }],
        }),
      });
      expect(res.status).toBe(403);
      const body = await res.json();
      expect(body.code).toBe('UPGRADE_REQUIRED');
    }
  });

  test('POST /api/tryon/render blocks SSRF URLs with 422', async () => {
    const photoBase64 = await makeSyntheticPersonDataUri();
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({ photoBase64 }),
    });
    const { mannequinSpec } = await deriveRes.json();

    const unsafeUris = [
      'http://127.0.0.1/secret.png',
      'https://169.254.169.254/latest/meta-data/',
      'https://10.0.0.5/garment.png',
      'https://[::1]/garment.png',
      'https://private-alias.example.com/garment.png',
      'file:///etc/passwd',
      '/etc/passwd',
    ];

    for (const imageUri of unsafeUris) {
      const res = await fetch(`${srv.baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
        body: JSON.stringify({
          mannequinSpec,
          garments: [{ id: 'g-ssrf', slot: 'top', imageUri }],
        }),
      });
      expect(res.status).toBe(422);
    }
  });

  test('POST /api/tryon/render composites 4 real garments in proper z-order', async () => {
    const photoBase64 = await makeSyntheticPersonDataUri();
    const deriveRes = await fetch(`${srv.baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({ photoBase64 }),
    });
    const { mannequinSpec } = await deriveRes.json();

    const [shoesUri, pantsUri, topUri, layerUri] = await Promise.all([
      makeGarmentDataUri('basic_brown_loafers.png'),
      makeGarmentDataUri('basic_brown_pants.png'),
      makeGarmentDataUri('basic_white_tshirt.png'),
      makeGarmentDataUri('basic_cardigan.png'),
    ]);

    const res = await fetch(`${srv.baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({
        mannequinSpec,
        garments: [
          { id: 'layer-1', slot: 'layer', imageUri: layerUri },
          { id: 'top-1', slot: 'top', imageUri: topUri },
          { id: 'shoes-1', slot: 'shoes', imageUri: shoesUri },
          { id: 'pants-1', slot: 'bottom', imageUri: pantsUri },
        ],
      }),
    });

    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.success).toBe(true);
    expect(body.width).toBe(768);
    expect(body.height).toBe(1024);
    expect(body.zOrder).toEqual(['shoes', 'bottom', 'top', 'layer']);
    expect(body.placements).toHaveLength(4);
    expect(body.resultImage.startsWith('data:image/png;base64,')).toBe(true);

    const outMeta = await sharp(Buffer.from(body.resultImage.split(',')[1], 'base64')).metadata();
    expect(outMeta.width).toBe(768);
    expect(outMeta.height).toBe(1024);
  });

  test('POST /try-on legacy compatibility returns image, resultUrl & mannequinSpec', async () => {
    authedUser = 'user-legacy-compat';
    const human_image = await makeSyntheticPersonDataUri();
    const garment_image = await makeGarmentDataUri('basic_polo_navy.png');

    const res = await fetch(`${srv.baseUrl}/try-on`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer tok' },
      body: JSON.stringify({
        human_image,
        garment_image,
        garment_type: 'upper_body',
        description: 'navy polo',
      }),
    });
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.success).toBe(true);
    expect(body.methodUsed).toBe('mannequin_composite_v1');
    expect(body.image).toBe(body.resultUrl);
    expect(body.image.startsWith('data:image/png;base64,')).toBe(true);
    expect(body.mannequinSpec.schemaVersion).toBe('mannequin-spec/v1');
  });
});
