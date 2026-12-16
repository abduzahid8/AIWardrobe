import express from 'express';
import http from 'node:http';
import { createMannequinTryonRouter } from '../routes/mannequinTryon.js';

describe('mannequin neural provider routes', () => {
  let server;
  let baseUrl;
  let tier = 'premium';
  let proxyEnabled = false;
  let proxyCall;

  beforeAll(async () => {
    const app = express();
    app.use(express.json());
    app.use(
      createMannequinTryonRouter({
        authenticateToken: (req, res, next) => {
          if (!req.headers.authorization) return res.status(401).json({ code: 'NO_TOKEN' });
          req.user = { id: 'test-user' };
          next();
        },
        requireTier: () => (req, res, next) =>
          tier === 'premium' ? next() : res.status(403).json({ code: 'UPGRADE_REQUIRED' }),
        cloudflareTryonProxy: async (...args) => {
          if (!proxyEnabled) {
            const error = new Error('Cloudflare try-on provider is not configured');
            error.statusCode = 503;
            error.code = 'TRYON_PROVIDER_UNAVAILABLE';
            throw error;
          }
          proxyCall = args;
          return {
            success: true,
            resultUrl: 'https://tryon.example.test/v1/tryon/results/private/m_h1_sh1_wt1_b1/example.webp',
            cacheHit: false,
            telemetry: { totalMs: 1200 },
          };
        },
      })
    );
    server = http.createServer(app);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    baseUrl = `http://127.0.0.1:${server.address().port}`;
  });

  afterAll(async () => {
    await new Promise((resolve) => server.close(resolve));
  });

  test('keeps authentication ahead of image processing', async () => {
    const response = await fetch(`${baseUrl}/api/mannequin/derive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ photoBase64: 'data:image/png;base64,AAAA' }),
    });

    expect(response.status).toBe(401);
  });

  test('keeps premium subscription enforcement and fails closed when provider is absent', async () => {
    const payload = {
      mannequinSpec: {
        schemaVersion: 'mannequin-spec/v1',
        landmarks: {},
        proportions: {},
      },
      garments: [{ id: 'g1', slot: 'top', imageUri: 'data:image/png;base64,AAAA' }],
    };
    const headers = { 'Content-Type': 'application/json', Authorization: 'Bearer test' };

    tier = 'free';
    const denied = await fetch(`${baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
    expect(denied.status).toBe(403);
    expect((await denied.json()).code).toBe('UPGRADE_REQUIRED');

    tier = 'premium';
    const unavailable = await fetch(`${baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
    });
    expect(unavailable.status).toBe(503);
    expect((await unavailable.json()).code).toBe('TRYON_PROVIDER_UNAVAILABLE');
  });

  test('forwards BodySpec3D bucket, garment URL, JWT, and idempotency key to the Worker proxy', async () => {
    proxyEnabled = true;
    const payload = {
      mannequinBucketId: 'm_h1_sh1_wt1_b1',
      photoProcessingConsent: true,
      garments: [
        {
          id: 'catalog-1',
          category: 'tops',
          imageUrl: 'https://images.example.com/top.png',
          source: 'user',
        },
      ],
    };
    const response = await fetch(`${baseUrl}/api/tryon/render`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer forwarded-token',
        'Idempotency-Key': 'f74e1265-4e31-4f4e-9db3-9bc5a995e72f',
      },
      body: JSON.stringify(payload),
    });

    expect(response.status).toBe(200);
    expect((await response.json()).resultUrl).toContain('/v1/tryon/results/private/');
    expect(proxyCall[0]).toMatchObject({
      mannequinBucketId: 'm_h1_sh1_wt1_b1',
      photoProcessingConsent: true,
    });
    expect(proxyCall[1]).toMatchObject({
      authorization: 'Bearer forwarded-token',
      idempotencyKey: 'f74e1265-4e31-4f4e-9db3-9bc5a995e72f',
    });
    proxyEnabled = false;
  });

  test('legacy requires explicit opt-in and never forwards the person photograph', async () => {
    const post = body => fetch(baseUrl + '/try-on', {
      method:'POST', headers:{'Content-Type':'application/json', Authorization:'Bearer legacy-token'},
      body: JSON.stringify(body),
    });
    const body = {human_image:'private-source-image', garment_image:'https://images.example.com/top.png',
      garment_type:'layer', mannequinBucketId:'f_h0_sh1_wt1_b1'};
    expect((await post(body)).status).toBe(400);
    proxyEnabled = true;
    const response = await post({...body, photoProcessingConsent:true});
    expect(response.status).toBe(200);
    expect((await response.json()).image).toContain('/v1/tryon/results/');
    expect(JSON.stringify(proxyCall)).not.toContain('private-source-image');
    expect(proxyCall[1].authorization).toBe('Bearer legacy-token');
    proxyEnabled = false;
  });
});
