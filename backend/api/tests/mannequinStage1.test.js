import express from 'express';
import http from 'node:http';
import { jest } from '@jest/globals';
import { createMannequinTryonRouter } from '../routes/mannequinTryon.js';
import {
  buildBodySpecProfileUpdate,
  persistBodySpec3DToProfile,
} from '../services/bodyProfilePersistence.js';
import { deriveBodySpec3D } from '../services/stage1Deriver.js';
import { mapToMannequinBucket } from '../../mannequin-stage1/bucketMapper.js';
import { isBodySpec3D } from '../../mannequin-stage1/bodySpec3d.js';

const bodySpec = {
  version: '3d_v1',
  source: 'mediapipe_cpu',
  genderModel: 'male',
  mannequinBucketId: 'm_h1_sh1_wt1_b1',
  bodyType: 'average',
  ratios: {
    shoulderToHip: 1.02,
    waistToHip: 0.88,
    torsoToLeg: 0.74,
    relativeMassIndex: 0.42,
  },
  estimatedMeasurementsCm: {
    heightCm: null,
    shoulderWidthCm: null,
    chestCm: null,
    waistCm: null,
    hipsCm: null,
    inseamCm: null,
  },
  framing: 'upper_body',
  confidence: { overall: 0.58, lowerBody: 'low' },
  unknowns: ['Lower body is cropped.'],
  mannequinViews: { frontUrl: null, left34Url: null, right34Url: null },
  retainSourcePhoto: false,
  derivedAt: '2026-01-01T00:00:00.000Z',
};

describe('Stage 1 bucket mapping and BodySpec3D', () => {
  test('requires an explicitly selected mannequin gender model and maps deterministically', () => {
    const buckets = [
      { id: 'm_h1_sh1_wt1_b0', gender: 'male', deform: { heightScale: 1, shoulderX: 1, chestX: 1, waistX: 0.75, hipX: 1, thighX: 0.9, armScale: 0.9 } },
      { id: 'm_h1_sh1_wt1_b3', gender: 'male', deform: { heightScale: 1, shoulderX: 1, chestX: 1, waistX: 1.15, hipX: 1, thighX: 1.2, armScale: 1.1 } },
      { id: 'f_h1_sh1_wt1_b0', gender: 'female', deform: { heightScale: 1, shoulderX: 1, chestX: 1, waistX: 0.75, hipX: 1, thighX: 0.9, armScale: 0.9 } },
    ];
    const observation = {
      ratios: { shoulderToHip: 1, waistToHip: 0.75, relativeMassIndex: 0 },
      poseQuality: 0.9,
      segmentationQuality: 0.9,
      confidence: { overall: 0.9 },
    };

    expect(() => mapToMannequinBucket(observation, undefined, buckets)).toThrow(/explicitly selected/);
    const result = mapToMannequinBucket(observation, 'male', buckets);
    expect(result.mannequinBucketId).toBe('m_h1_sh1_wt1_b0');
    expect(mapToMannequinBucket(observation, 'male', buckets)).toEqual(result);
    expect(isBodySpec3D(bodySpec)).toBe(true);
    expect(isBodySpec3D({ ...bodySpec, retainSourcePhoto: true })).toBe(false);
  });

  test('keeps default inference local, discards source bytes, and leaves unknown measurements null', async () => {
    const analyzeImage = jest.fn(async () => ({
      ratios: { shoulderToHip: 1, waistToHip: 0.8, torsoToLeg: null, relativeMassIndex: 0.3 },
      framing: 'upper_body',
      poseQuality: 0.8,
      segmentationQuality: 0.9,
      lowerBody: 'low',
      silhouetteWidths: { shoulder: 0.2, waist: null, hip: null },
      unknowns: ['Lower-body proportions are uncertain because the legs are cropped or occluded.'],
      confidence: { overall: 0.82, lowerBody: 'low' },
    }));
    const refineWithOpenRouter = jest.fn();
    const result = await deriveBodySpec3D({
      photoBase64: 'data:image/png;base64,AAAA',
      genderModel: 'male',
    }, { analyzeImage, refineWithOpenRouter });

    expect(analyzeImage).toHaveBeenCalledTimes(1);
    expect(refineWithOpenRouter).not.toHaveBeenCalled();
    expect(result.bodySpec.source).toBe('mediapipe_cpu');
    expect(result.bodySpec.estimatedMeasurementsCm).toEqual({
      heightCm: null,
      shoulderWidthCm: null,
      chestCm: null,
      waistCm: null,
      hipsCm: null,
      inseamCm: null,
    });
    expect(result.bodySpec.framing).toBe('upper_body');
    expect(result.bodySpec.confidence.lowerBody).toBe('low');
    expect(result.bodySpec.retainSourcePhoto).toBe(false);
    expect(result.bodySpec).not.toHaveProperty('photoBase64');
    expect(result.bodySpec).not.toHaveProperty('photoUrl');
  });

  test('refuses photo transmission to OpenRouter unless server opt-in is enabled', async () => {
    const previousValue = process.env.STAGE1_ENABLE_OPENROUTER_VLM;
    delete process.env.STAGE1_ENABLE_OPENROUTER_VLM;
    try {
      await expect(deriveBodySpec3D({
        photoBase64: 'data:image/png;base64,AAAA',
        genderModel: 'male',
        useVlmRefinement: true,
      }, {
        analyzeImage: jest.fn(),
        refineWithOpenRouter: jest.fn(),
      })).rejects.toMatchObject({ code: 'STAGE1_VLM_DISABLED' });
    } finally {
      if (previousValue === undefined) delete process.env.STAGE1_ENABLE_OPENROUTER_VLM;
      else process.env.STAGE1_ENABLE_OPENROUTER_VLM = previousValue;
    }
  });
});

describe('BodySpec3D persistence', () => {
  test('never retains the source photo and preserves stored height when the derivation has none', () => {
    const updates = buildBodySpecProfileUpdate({
      version: 4,
      privacy: { retainSourcePhoto: true, retainMesh: false },
      height_value_cm: 181,
      height_source: 'manual',
    }, bodySpec);

    expect(updates.version).toBe(5);
    expect(updates.privacy).toEqual({ retainSourcePhoto: false, retainMesh: false });
    expect(updates.height_value_cm).toBeUndefined();
    expect(updates.mannequin_spec).toEqual(bodySpec);
  });

  test('updates only the profile owned by the authenticated user', async () => {
    const existing = { id: 'profile-1', user_id: 'user-1', version: 1, privacy: {} };
    const captured = {};
    const query = {
      select: jest.fn(() => query),
      eq: jest.fn(() => query),
      maybeSingle: jest.fn(async () => ({ data: existing, error: null })),
      update: jest.fn((updates) => {
        captured.updates = updates;
        return query;
      }),
      single: jest.fn(async () => ({ data: { ...existing, ...captured.updates }, error: null })),
    };
    const client = { from: jest.fn(() => query) };

    const saved = await persistBodySpec3DToProfile(client, {
      userId: 'user-1',
      profileId: 'profile-1',
      bodySpec,
    });

    expect(saved.mannequin_spec).toEqual(bodySpec);
    expect(query.eq).toHaveBeenNthCalledWith(1, 'id', 'profile-1');
    expect(query.eq).toHaveBeenNthCalledWith(2, 'user_id', 'user-1');
    expect(captured.updates.privacy.retainSourcePhoto).toBe(false);
  });
});

describe('POST /api/mannequin/derive', () => {
  let server;
  let baseUrl;
  let derive;
  let persist;

  beforeAll(async () => {
    derive = jest.fn(async () => ({ success: true, bodySpec, diagnostics: { elapsedMs: 42 } }));
    persist = jest.fn(async ({ profileId }) => ({ id: profileId }));
    const app = express();
    app.use(express.json());
    app.use(createMannequinTryonRouter({
      authenticateToken: (req, res, next) => {
        req.user = { id: 'user-1' };
        next();
      },
      deriveBodySpec3D: derive,
      persistBodySpec3D: persist,
    }));
    server = http.createServer(app);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    baseUrl = `http://127.0.0.1:${server.address().port}`;
  });

  afterAll(async () => {
    if (server) await new Promise((resolve) => server.close(resolve));
  });

  beforeEach(() => {
    derive.mockClear();
    persist.mockClear();
  });

  test('requires explicit consent and does not echo the submitted photo in errors', async () => {
    const photoBase64 = 'data:image/png;base64,AAAA';
    const response = await fetch(`${baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ photoBase64, genderModel: 'male' }),
    });
    const result = await response.json();

    expect(response.status).toBe(400);
    expect(JSON.stringify(result)).not.toContain(photoBase64);
    expect(derive).not.toHaveBeenCalled();
  });

  test('derives locally by default and persists only to the supplied profile id', async () => {
    const profileId = 'a32ba4a9-35d8-4ed1-95c9-b3f8021199a1';
    const response = await fetch(`${baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        photoBase64: 'data:image/png;base64,AAAA',
        genderModel: 'female',
        photoProcessingConsent: true,
        bodyProfileId: profileId,
      }),
    });
    const result = await response.json();

    expect(response.status).toBe(200);
    expect(result.bodySpec).toEqual(bodySpec);
    expect(result.persistedProfileId).toBe(profileId);
    expect(derive.mock.calls[0][0]).toMatchObject({
      genderModel: 'female',
      useVlmRefinement: false,
    });
    expect(persist).toHaveBeenCalledWith({ userId: 'user-1', profileId, bodySpec });
  });
});
