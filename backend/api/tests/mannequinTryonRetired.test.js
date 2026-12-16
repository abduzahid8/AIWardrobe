import express from 'express';
import http from 'node:http';
import { createMannequinTryonRouter } from '../routes/mannequinTryon.js';

describe('retired mannequin provider routes', () => {
  let server;
  let baseUrl;
  let tier = 'premium';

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
      })
    );
    server = http.createServer(app);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    baseUrl = `http://127.0.0.1:${server.address().port}`;
  });

  afterAll(async () => {
    await new Promise((resolve) => server.close(resolve));
  });

  test('keeps authentication ahead of retired provider responses', async () => {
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
});
