/**
 * Live Express HTTP Server End-to-End Tests for Mannequin Try-On
 *
 * Boots a real Express app over an ephemeral localhost TCP port (`http.createServer(app)`)
 * using the real unmocked `mannequinDeriver.js`, real unmocked `mannequinRenderer.js`,
 * real `createMannequinTryonRouter`, Helmet, CORS, JSON parser, rate limiters, and validators.
 *
 * Exercises actual real-person JPEG bytes from `scripts/mannequin-eval/dataset/people/`
 * and actual real garment images from `scripts/mannequin-eval/dataset/garments/`.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import cors from 'cors';
import express from 'express';
import helmet from 'helmet';
import sharp from 'sharp';
import { requireTier, clearTierCache } from '../middleware/subscriptionGuard.js';
import { createMannequinTryonRouter } from '../routes/mannequinTryon.js';
import { clearDerivationCache } from '../services/mannequinDeriver.js';
import { clearRendererCaches } from '../services/mannequinRenderer.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../../..');
const PEOPLE_DIR = path.join(REPO_ROOT, 'scripts/mannequin-eval/dataset/people');
const GARMENTS_DIR = path.join(REPO_ROOT, 'scripts/mannequin-eval/dataset/garments');

const REQUIRED_LANDMARKS = [
  'crown',
  'chin',
  'neckBase',
  'leftShoulder',
  'rightShoulder',
  'chestCenter',
  'leftWaist',
  'rightWaist',
  'leftHip',
  'rightHip',
  'pelvisCenter',
  'leftElbow',
  'rightElbow',
  'leftWrist',
  'rightWrist',
  'leftKnee',
  'rightKnee',
  'leftAnkle',
  'rightAnkle',
  'leftFoot',
  'rightFoot',
];

const REQUIRED_PROPORTIONS = [
  'silhouetteAspectRatio',
  'shoulderWidthRatio',
  'chestWidthRatio',
  'waistWidthRatio',
  'hipWidthRatio',
  'thighWidthRatio',
  'headHeightRatio',
  'torsoLengthRatio',
  'legLengthRatio',
  'armLengthRatio',
  'shoulderToHipRatio',
  'waistToHipRatio',
  'shoulderTiltDeg',
];

const COLD_DERIVE_BUDGET_MS = 3500;
const COLD_RENDER_BUDGET_MS = 5000;
const WARM_RENDER_BUDGET_MS = 1500;

function readRealImageDataUri(dir, filename) {
  const fullPath = path.join(dir, filename);
  if (!fs.existsSync(fullPath)) {
    throw new Error(
      `Missing real eval asset at ${fullPath}. Run "node scripts/mannequin-eval/assemble_dataset.mjs" first.`
    );
  }
  const buf = fs.readFileSync(fullPath);
  const ext = path.extname(filename).toLowerCase();
  const mime = ext === '.png' ? 'image/png' : ext === '.webp' ? 'image/webp' : 'image/jpeg';
  const base64 = buf.toString('base64');
  return {
    buffer: buf,
    base64,
    sha256: crypto.createHash('sha256').update(buf).digest('hex'),
    dataUri: `data:${mime};base64,${base64}`,
  };
}

function hexLuminance(hex) {
  expect(hex).toMatch(/^#[0-9A-Fa-f]{6}$/);
  const clean = hex.slice(1);
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function assertValidMannequinSpec(spec) {
  expect(spec).toBeDefined();
  expect(spec.schemaVersion).toBe('mannequin-spec/v1');
  expect(spec.id).toMatch(/^mq_[a-f0-9]{16}$/);
  expect(spec.sourcePhotoSha256).toMatch(/^[a-f0-9]{64}$/);
  expect(['ectomorph', 'average', 'mesomorph', 'endomorph', 'hourglass', 'pear']).toContain(spec.bodyType);
  expect(['male', 'female', 'neutral']).toContain(spec.genderPresentation);
  expect(['front_standing', 'three_quarter', 'relaxed_asymmetric', 'upper_body_only', 'unknown']).toContain(
    spec.pose?.type
  );
  expect(['full_body', 'three_quarter_body', 'upper_body', 'unknown']).toContain(spec.pose?.framing);
  expect(Number.isFinite(spec.pose?.facingAngleDeg)).toBe(true);

  for (const key of REQUIRED_LANDMARKS) {
    const pt = spec.landmarks?.[key];
    expect(pt).toBeDefined();
    expect(Number.isFinite(pt.x)).toBe(true);
    expect(Number.isFinite(pt.y)).toBe(true);
    expect(pt.x).toBeGreaterThanOrEqual(0);
    expect(pt.x).toBeLessThanOrEqual(1);
    expect(pt.y).toBeGreaterThanOrEqual(0);
    expect(pt.y).toBeLessThanOrEqual(1);
  }

  for (const key of REQUIRED_PROPORTIONS) {
    const val = spec.proportions?.[key];
    expect(Number.isFinite(val)).toBe(true);
  }

  expect(spec.appearance?.skinToneHex).toMatch(/^#[0-9A-Fa-f]{6}$/);
  expect(spec.appearance?.skinShadowHex).toMatch(/^#[0-9A-Fa-f]{6}$/);
  expect(spec.appearance?.skinHighlightHex).toMatch(/^#[0-9A-Fa-f]{6}$/);
  expect(Number.isFinite(spec.confidence?.score)).toBe(true);
  expect(spec.confidence.score).toBeGreaterThanOrEqual(0);
  expect(spec.confidence.score).toBeLessThanOrEqual(1);
}

function assertNoSourcePhotoRetained(responseBody, rawBase64, expectedSha256) {
  const spec = responseBody.mannequinSpec;
  expect(spec.sourcePhotoSha256).toBe(expectedSha256);

  // Privacy flag checks if present on spec or top-level response
  if (spec.privacy !== undefined) {
    expect(spec.privacy.retainSourcePhoto).toBe(false);
  }
  if (spec.retainSourcePhoto !== undefined) {
    expect(spec.retainSourcePhoto).toBe(false);
  }
  if (responseBody.retainSourcePhoto !== undefined) {
    expect(responseBody.retainSourcePhoto).toBe(false);
  }
  // Ensure explicit privacy-safe defaults: no raw photo URI or base64 payload leaked
  expect(spec.photoBase64).toBeUndefined();
  expect(spec.photoUrl).toBeUndefined();
  expect(spec.sourcePhotoUri).toBeUndefined();
  expect(spec.sourcePhotoBase64).toBeUndefined();

  const serialized = JSON.stringify(responseBody);
  expect(serialized.length).toBeLessThan(16 * 1024);
  expect(serialized).not.toContain('data:image/');
  const sampleSlice = rawBase64.slice(32, 128);
  expect(sampleSlice.length).toBe(96);
  expect(serialized).not.toContain(sampleSlice);
}

async function decodeAndVerifyPngDataUri(dataUri, expectedW = 768, expectedH = 1024) {
  expect(typeof dataUri).toBe('string');
  expect(dataUri.startsWith('data:image/png;base64,')).toBe(true);
  const pngBuffer = Buffer.from(dataUri.slice('data:image/png;base64,'.length), 'base64');
  expect(pngBuffer.length).toBeGreaterThan(10 * 1024);

  // PNG magic header
  expect(pngBuffer.subarray(0, 8)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));

  const img = sharp(pngBuffer);
  const meta = await img.metadata();
  expect(meta.format).toBe('png');
  expect(meta.width).toBe(expectedW);
  expect(meta.height).toBe(expectedH);

  const stats = await img.stats();
  const maxStdev = Math.max(...stats.channels.slice(0, 3).map((c) => c.stdev || 0));
  expect(maxStdev).toBeGreaterThanOrEqual(15);

  return {
    buffer: pngBuffer,
    sha256: crypto.createHash('sha256').update(pngBuffer).digest('hex'),
    maxStdev,
    meta,
  };
}

describe('Mannequin Try-On Live Express HTTP Server E2E (Real Photos & Real Garments)', () => {
  let server;
  let baseUrl;
  let outboundFetchAttempts = [];
  let userTierById = new Map();

  // Preload real open-license people & garments from dataset
  const realPeople = {};
  const realGarments = {};

  beforeAll(async () => {
    clearDerivationCache();
    clearRendererCaches();
    clearTierCache();

    for (const [key, file] of [
      ['slimM', 'person_01_slim_m.jpg'],
      ['slimF', 'person_02_slim_f.jpg'],
      ['athM', 'person_05_ath_m1.jpg'],
      ['curvyF', 'person_08_curvy_f2.jpg'],
      ['endoM', 'person_09_endo_m1.jpg'],
    ]) {
      realPeople[key] = readRealImageDataUri(PEOPLE_DIR, file);
    }

    for (const [key, file] of [
      ['whiteTee', 'basic_white_tshirt.png'],
      ['navyPolo', 'basic_polo_navy.png'],
      ['cardigan', 'basic_cardigan.png'],
      ['brownPants', 'basic_brown_pants.png'],
      ['brownLoafers', 'basic_brown_loafers.png'],
      ['linenShirt', 'cat_shirt_aurelien.jpg'],
      ['navyBlazer', 'cat_jacket_boglioli.jpg'],
      ['taupeTrousers', 'cat_trouser_aurelien.jpg'],
      ['blackTrousers', 'cat_trouser_officine.jpg'],
      ['oxfordsBerluti', 'cat_shoes_berluti.jpg'],
      ['oxfordsEdward', 'cat_shoes_edward.jpg'],
    ]) {
      realGarments[key] = readRealImageDataUri(GARMENTS_DIR, file);
    }

    // Boot real Express app with full production middleware stack & unmocked deriver/renderer
    const app = express();
    app.set('trust proxy', 1);
    app.use(
      helmet({
        crossOriginResourcePolicy: { policy: 'cross-origin' },
        contentSecurityPolicy: false,
      })
    );
    app.use(cors({ origin: true, credentials: true }));
    app.use(express.json({ limit: '20mb' }));
    app.use(express.urlencoded({ limit: '20mb', extended: true }));

    const mannequinRouter = createMannequinTryonRouter({
      // Real unmocked deriveMannequinFromPhoto and renderMultiGarmentTryOn are used by default!
      authenticateToken: (req, res, next) => {
        const auth = req.headers.authorization || '';
        if (!auth.startsWith('Bearer ')) {
          return res.status(401).json({ error: 'Authentication required', code: 'NO_TOKEN' });
        }
        const token = auth.slice('Bearer '.length).trim();
        if (!token || token === 'invalid-token') {
          return res.status(401).json({ error: 'Invalid or expired token', code: 'INVALID_TOKEN' });
        }
        req.user = {
          id: String(req.headers['x-test-user'] || 'live-e2e-user'),
          email: 'live-e2e@aiwardrobe.test',
        };
        return next();
      },
      requireTier: (minTier) =>
        requireTier(minTier, {
          getUserTier: async (uid) => userTierById.get(uid) || 'premium',
        }),
      dnsLookup: async (host) => {
        if (host === 'private-rebind.example.com') {
          return [
            { address: '93.184.216.34', family: 4 },
            { address: '10.0.0.9', family: 4 },
          ];
        }
        return [{ address: '93.184.216.34', family: 4 }];
      },
      fetchImpl: async (url) => {
        outboundFetchAttempts.push(url);
        throw new Error(`Unexpected outbound fetch in live E2E test: ${url}`);
      },
    });

    app.use('/', mannequinRouter);
    app.get('/health', (_req, res) => {
      res.json({ status: 'ok', timestamp: new Date().toISOString() });
    });
    app.use((err, _req, res, _next) => {
      res.status(err.status || 500).json({ error: err.message || 'Internal server error' });
    });

    server = http.createServer(app);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const { port } = server.address();
    baseUrl = `http://127.0.0.1:${port}`;
  });

  afterAll(async () => {
    if (server) {
      await new Promise((resolve) => server.close(resolve));
    }
  });

  beforeEach(() => {
    outboundFetchAttempts = [];
    userTierById = new Map();
  });

  test('GET /health responds 200 with Helmet security headers', async () => {
    const res = await fetch(`${baseUrl}/health`);
    expect(res.status).toBe(200);
    expect(res.headers.get('x-content-type-options')).toBe('nosniff');
    const body = await res.json();
    expect(body.status).toBe('ok');
  });

  test('POST /api/mannequin/derive produces valid MannequinSpec, accurate skin-tone separation, and zero retained photo bytes on real JPEGs', async () => {
    clearDerivationCache();

    const subjects = [
      { key: 'slimM', gender: 'male', toneGroup: 'fair' },
      { key: 'slimF', gender: 'female', toneGroup: 'fair' },
      { key: 'athM', gender: 'male', toneGroup: 'dark' },
      { key: 'curvyF', gender: 'female', toneGroup: 'dark' },
      { key: 'endoM', gender: 'male', toneGroup: 'fair' },
    ];

    const derivedByKey = {};

    for (const subj of subjects) {
      const photo = realPeople[subj.key];
      const t0 = performance.now();
      const res = await fetch(`${baseUrl}/api/mannequin/derive`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': `derive-${subj.key}`,
        },
        body: JSON.stringify({
          photoBase64: photo.dataUri,
          gender: subj.gender,
          useVlmRefinement: false,
        }),
      });
      const elapsedMs = performance.now() - t0;

      expect(res.status).toBe(200);
      expect(elapsedMs).toBeLessThanOrEqual(COLD_DERIVE_BUDGET_MS);

      const body = await res.json();
      expect(body.success).toBe(true);
      expect(body.cached).toBe(false);
      assertValidMannequinSpec(body.mannequinSpec);
      assertNoSourcePhotoRetained(body, photo.base64, photo.sha256);

      derivedByKey[subj.key] = {
        spec: body.mannequinSpec,
        luma: hexLuminance(body.mannequinSpec.appearance.skinToneHex),
        coldMs: elapsedMs,
      };
    }

    // Skin tone range accuracy: fair subjects clearly brighter than dark-skinned subjects
    expect(derivedByKey.slimM.luma).toBeGreaterThanOrEqual(145);
    expect(derivedByKey.slimF.luma).toBeGreaterThanOrEqual(145);
    expect(derivedByKey.endoM.luma).toBeGreaterThanOrEqual(145);
    expect(derivedByKey.athM.luma).toBeGreaterThanOrEqual(40);
    expect(derivedByKey.athM.luma).toBeLessThanOrEqual(155);
    expect(derivedByKey.curvyF.luma).toBeGreaterThanOrEqual(35);
    expect(derivedByKey.curvyF.luma).toBeLessThanOrEqual(145);

    const minFairLuma = Math.min(derivedByKey.slimM.luma, derivedByKey.slimF.luma, derivedByKey.endoM.luma);
    const maxDarkLuma = Math.max(derivedByKey.athM.luma, derivedByKey.curvyF.luma);
    expect(minFairLuma - maxDarkLuma).toBeGreaterThan(25);

    // Warm cache replay check
    const warmStart = performance.now();
    const warmRes = await fetch(`${baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer live-valid-token',
        'x-test-user': 'derive-slimM',
      },
      body: JSON.stringify({
        photoBase64: realPeople.slimM.dataUri,
        gender: 'male',
        useVlmRefinement: false,
      }),
    });
    const warmMs = performance.now() - warmStart;
    expect(warmRes.status).toBe(200);
    const warmBody = await warmRes.json();
    expect(warmBody.cached).toBe(true);
    expect(warmBody.mannequinSpec.id).toBe(derivedByKey.slimM.spec.id);
    expect(warmMs).toBeLessThan(250);
  }, 30000);

  test('POST /api/tryon/render composites full 4-piece layered outfit (cold + warm) within latency budget', async () => {
    clearDerivationCache();
    clearRendererCaches();

    const deriveRes = await fetch(`${baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer live-valid-token',
        'x-test-user': 'render-4pc-user',
      },
      body: JSON.stringify({
        photoBase64: realPeople.slimM.dataUri,
        gender: 'male',
        useVlmRefinement: false,
      }),
    });
    expect(deriveRes.status).toBe(200);
    const { mannequinSpec } = await deriveRes.json();

    const payload = {
      mannequinSpec,
      outputWidth: 768,
      outputHeight: 1024,
      includePlacements: true,
      garments: [
        {
          id: 'cat_jacket_boglioli',
          name: 'Virgin Wool Fresco Suit Jacket',
          slot: 'layer',
          category: 'outerwear',
          subCategory: 'blazer',
          fitIntent: 'regular',
          tuckPolicy: 'untucked',
          imageUri: realGarments.navyBlazer.dataUri,
        },
        {
          id: 'cat_shirt_aurelien',
          name: 'White Linen Pop-over Shirt',
          slot: 'top',
          category: 'tops',
          subCategory: 'shirt',
          fitIntent: 'regular',
          tuckPolicy: 'tucked',
          imageUri: realGarments.linenShirt.dataUri,
        },
        {
          id: 'cat_shoes_edward',
          name: 'Chelsea Cap-Toe Oxford Shoes',
          slot: 'shoes',
          category: 'shoes',
          subCategory: 'oxfords',
          imageUri: realGarments.oxfordsEdward.dataUri,
        },
        {
          id: 'cat_trouser_aurelien',
          name: 'Ash Grey Linen Soleil Trousers',
          slot: 'bottom',
          category: 'bottoms',
          subCategory: 'trousers',
          imageUri: realGarments.taupeTrousers.dataUri,
        },
      ],
    };

    // Cold render
    const coldT0 = performance.now();
    const coldRes = await fetch(`${baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer live-valid-token',
        'x-test-user': 'render-4pc-user',
      },
      body: JSON.stringify(payload),
    });
    const coldMs = performance.now() - coldT0;

    expect(coldRes.status).toBe(200);
    expect(coldMs).toBeLessThanOrEqual(COLD_RENDER_BUDGET_MS);

    const coldBody = await coldRes.json();
    expect(coldBody.success).toBe(true);
    expect(coldBody.width).toBe(768);
    expect(coldBody.height).toBe(1024);
    // Tucked shirt renders underneath trouser waistband, with blazer outermost
    expect(coldBody.zOrder).toEqual(['shoes', 'top', 'bottom', 'layer']);
    expect(coldBody.placements).toHaveLength(4);

    let prevZ = -Infinity;
    for (const pl of coldBody.placements) {
      expect(pl.zIndex).toBeGreaterThanOrEqual(prevZ);
      prevZ = pl.zIndex;
      expect(pl.targetBox.x).toBeGreaterThanOrEqual(0);
      expect(pl.targetBox.y).toBeGreaterThanOrEqual(0);
      expect(pl.targetBox.x + pl.targetBox.width).toBeLessThanOrEqual(768);
      expect(pl.targetBox.y + pl.targetBox.height).toBeLessThanOrEqual(1024);
    }

    const coldPng = await decodeAndVerifyPngDataUri(coldBody.resultImage, 768, 1024);

    // Warm render (caches populated)
    const warmT0 = performance.now();
    const warmRes = await fetch(`${baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer live-valid-token',
        'x-test-user': 'render-4pc-user',
      },
      body: JSON.stringify(payload),
    });
    const warmMs = performance.now() - warmT0;

    expect(warmRes.status).toBe(200);
    expect(warmMs).toBeLessThanOrEqual(WARM_RENDER_BUDGET_MS);
    const warmBody = await warmRes.json();
    expect(warmBody.diagnostics?.cacheHits?.mannequin).toBe(true);
    expect(warmBody.diagnostics?.cacheHits?.garments).toBe(4);
    const warmPng = await decodeAndVerifyPngDataUri(warmBody.resultImage, 768, 1024);
    expect(warmPng.sha256).toBe(coldPng.sha256);
  }, 30000);

  test('POST /api/tryon/render supports single-garment, 2-piece, and 3-piece no-outerwear outfits with distinct progressive outputs', async () => {
    const deriveRes = await fetch(`${baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer live-valid-token',
        'x-test-user': 'render-no-outer-u',
      },
      body: JSON.stringify({
        photoBase64: realPeople.curvyF.dataUri,
        gender: 'female',
        useVlmRefinement: false,
      }),
    });
    expect(deriveRes.status).toBe(200);
    const { mannequinSpec } = await deriveRes.json();

    const stages = [
      {
        name: 'single-top',
        expectedZOrder: ['top'],
        garments: [
          {
            id: 'basic_white_tshirt',
            name: 'White Crewneck T-Shirt',
            slot: 'top',
            category: 'tops',
            subCategory: 't-shirt',
            fitIntent: 'regular',
            tuckPolicy: 'auto',
            imageUri: realGarments.whiteTee.dataUri,
          },
        ],
      },
      {
        name: 'two-piece-no-outerwear',
        expectedZOrder: ['bottom', 'top'],
        garments: [
          {
            id: 'basic_white_tshirt',
            name: 'White Crewneck T-Shirt',
            slot: 'top',
            category: 'tops',
            subCategory: 't-shirt',
            fitIntent: 'regular',
            tuckPolicy: 'auto',
            imageUri: realGarments.whiteTee.dataUri,
          },
          {
            id: 'cat_trouser_officine',
            name: 'Belted Virgin Wool Suit Trousers',
            slot: 'bottom',
            category: 'bottoms',
            subCategory: 'trousers',
            imageUri: realGarments.blackTrousers.dataUri,
          },
        ],
      },
      {
        name: 'three-piece-no-outerwear',
        expectedZOrder: ['shoes', 'bottom', 'top'],
        garments: [
          {
            id: 'cat_shoes_berluti',
            name: 'Leather Oxford Shoes',
            slot: 'shoes',
            category: 'shoes',
            subCategory: 'oxfords',
            imageUri: realGarments.oxfordsBerluti.dataUri,
          },
          {
            id: 'basic_white_tshirt',
            name: 'White Crewneck T-Shirt',
            slot: 'top',
            category: 'tops',
            subCategory: 't-shirt',
            fitIntent: 'regular',
            tuckPolicy: 'auto',
            imageUri: realGarments.whiteTee.dataUri,
          },
          {
            id: 'cat_trouser_officine',
            name: 'Belted Virgin Wool Suit Trousers',
            slot: 'bottom',
            category: 'bottoms',
            subCategory: 'trousers',
            imageUri: realGarments.blackTrousers.dataUri,
          },
        ],
      },
    ];

    const stageHashes = new Set();
    for (const stage of stages) {
      const t0 = performance.now();
      const res = await fetch(`${baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': 'render-no-outer-u',
        },
        body: JSON.stringify({
          mannequinSpec,
          outputWidth: 768,
          outputHeight: 1024,
          includePlacements: true,
          garments: stage.garments,
        }),
      });
      const elapsedMs = performance.now() - t0;

      expect(res.status).toBe(200);
      expect(elapsedMs).toBeLessThanOrEqual(COLD_RENDER_BUDGET_MS);

      const body = await res.json();
      expect(body.success).toBe(true);
      expect(body.zOrder).toEqual(stage.expectedZOrder);
      expect(body.placements).toHaveLength(stage.garments.length);

      const png = await decodeAndVerifyPngDataUri(body.resultImage, 768, 1024);
      stageHashes.add(png.sha256);
    }

    expect(stageHashes.size).toBe(stages.length);
  }, 30000);

  test('POST /api/tryon/render adapts identical no-outerwear outfit across distinct real body types', async () => {
    const outfitGarments = [
      {
        id: 'basic_polo_navy',
        name: 'Navy Piqué Polo Shirt',
        slot: 'top',
        category: 'tops',
        subCategory: 'polo',
        fitIntent: 'slim',
        imageUri: realGarments.navyPolo.dataUri,
      },
      {
        id: 'cat_trouser_aurelien',
        name: 'Ash Grey Linen Trousers',
        slot: 'bottom',
        category: 'bottoms',
        subCategory: 'trousers',
        imageUri: realGarments.taupeTrousers.dataUri,
      },
      {
        id: 'basic_brown_loafers',
        name: 'Brown Suede Loafers',
        slot: 'shoes',
        category: 'shoes',
        subCategory: 'loafers',
        imageUri: realGarments.brownLoafers.dataUri,
      },
    ];

    const outputs = [];
    for (const [idx, key] of ['slimM', 'curvyF', 'endoM'].entries()) {
      const dRes = await fetch(`${baseUrl}/api/mannequin/derive`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': `cross-body-${idx}`,
        },
        body: JSON.stringify({
          photoBase64: realPeople[key].dataUri,
          useVlmRefinement: false,
        }),
      });
      expect(dRes.status).toBe(200);
      const { mannequinSpec } = await dRes.json();

      const rRes = await fetch(`${baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': `cross-body-${idx}`,
        },
        body: JSON.stringify({
          mannequinSpec,
          outputWidth: 768,
          outputHeight: 1024,
          includePlacements: true,
          garments: outfitGarments,
        }),
      });
      expect(rRes.status).toBe(200);
      const body = await rRes.json();
      const png = await decodeAndVerifyPngDataUri(body.resultImage, 768, 1024);
      const topBox = body.placements.find((p) => p.slot === 'top')?.targetBox;
      const bottomBox = body.placements.find((p) => p.slot === 'bottom')?.targetBox;
      outputs.push({
        key,
        sha256: png.sha256,
        topWidth: topBox?.width,
        bottomWidth: bottomBox?.width,
      });
    }

    // All 3 bodies must produce unique rendered PNG outputs
    expect(new Set(outputs.map((o) => o.sha256)).size).toBe(3);
    // Garment geometry must adapt across slim vs curvy vs endomorph bodies
    const uniqueTopWidths = new Set(outputs.map((o) => Math.round(o.topWidth)));
    const uniqueBottomWidths = new Set(outputs.map((o) => Math.round(o.bottomWidth)));
    expect(uniqueTopWidths.size + uniqueBottomWidths.size).toBeGreaterThanOrEqual(4);
  }, 30000);

  test('enforces live auth (401), subscription tier (403), validation (400), and SSRF guardrails (422) without outbound fetches', async () => {
    // 1. 401 unauthenticated (no header & invalid token)
    for (const [ep, payload] of [
      ['/api/mannequin/derive', { photoBase64: realPeople.slimM.dataUri }],
      ['/api/tryon/render', { mannequinSpec: {}, garments: [] }],
      ['/try-on', { human_image: realPeople.slimM.dataUri, garment_image: realGarments.whiteTee.dataUri }],
    ]) {
      const noAuth = await fetch(`${baseUrl}${ep}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      expect(noAuth.status).toBe(401);

      const badAuth = await fetch(`${baseUrl}${ep}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer invalid-token' },
        body: JSON.stringify(payload),
      });
      expect(badAuth.status).toBe(401);
    }

    // Derive a valid spec for render guardrail checks
    const dRes = await fetch(`${baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer live-valid-token',
        'x-test-user': 'guardrail-u',
      },
      body: JSON.stringify({
        photoBase64: realPeople.slimM.dataUri,
        useVlmRefinement: false,
      }),
    });
    expect(dRes.status).toBe(200);
    const { mannequinSpec } = await dRes.json();

    // 2. 403 UPGRADE_REQUIRED for free user on /api/tryon/render
    userTierById.set('free-tier-user', 'free');
    const freeRes = await fetch(`${baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer live-valid-token',
        'x-test-user': 'free-tier-user',
      },
      body: JSON.stringify({
        mannequinSpec,
        garments: [{ id: 'g1', slot: 'top', imageUri: realGarments.whiteTee.dataUri }],
      }),
    });
    expect(freeRes.status).toBe(403);
    expect((await freeRes.json()).code).toBe('UPGRADE_REQUIRED');

    // 3. 400 validation errors on derive & render
    for (const badDerive of [
      {},
      { photoBase64: realPeople.slimM.dataUri, heightCm: 40 },
      { photoBase64: realPeople.slimM.dataUri, gender: 'invalid_gender' },
      { photoUrl: 'short' },
    ]) {
      const r = await fetch(`${baseUrl}/api/mannequin/derive`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': 'guardrail-val-u',
        },
        body: JSON.stringify(badDerive),
      });
      expect(r.status).toBe(400);
    }

    for (const badRender of [
      { mannequinSpec, garments: [] },
      { mannequinSpec, garments: [{ id: 'g1', slot: 'invalid_slot', imageUri: realGarments.whiteTee.dataUri }] },
      { mannequinSpec: { ...mannequinSpec, schemaVersion: 'wrong/v0' }, garments: [{ id: 'g1', slot: 'top', imageUri: realGarments.whiteTee.dataUri }] },
      { mannequinSpec, garments: [{ id: 'g1', slot: 'top', imageUri: realGarments.whiteTee.dataUri }], outputWidth: 100 },
    ]) {
      const r = await fetch(`${baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': 'guardrail-val-u',
        },
        body: JSON.stringify(badRender),
      });
      expect(r.status).toBe(400);
    }

    // 4. SSRF URLs blocked on BOTH /api/mannequin/derive and /api/tryon/render with ZERO outbound fetches
    const ssrfUrls = [
      'http://127.0.0.1/secret.jpg',
      'https://169.254.169.254/latest/meta-data/',
      'https://10.0.0.5/garment.png',
      'https://[::1]/garment.png',
      'https://localhost./garment.png',
      'https://private-rebind.example.com/garment.png',
      'file:///etc/passwd',
    ];

    for (const url of ssrfUrls) {
      const rDerive = await fetch(`${baseUrl}/api/mannequin/derive`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': 'guardrail-ssrf-d',
        },
        body: JSON.stringify({ photoUrl: url, useVlmRefinement: false }),
      });
      expect([400, 422]).toContain(rDerive.status);

      const rRender = await fetch(`${baseUrl}/api/tryon/render`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer live-valid-token',
          'x-test-user': 'guardrail-ssrf-r',
        },
        body: JSON.stringify({
          mannequinSpec,
          garments: [{ id: 'ssrf-g', slot: 'top', imageUri: url }],
        }),
      });
      expect([400, 422]).toContain(rRender.status);
    }

    expect(outboundFetchAttempts).toHaveLength(0);
  });
});
