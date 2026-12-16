import { createHmac } from 'node:crypto';
import { createCloudflareTryonProxy, makeWorkerPayload } from '../services/cloudflareTryonProxy.js';

describe('Cloudflare try-on proxy', () => {
  test('signs the exact JSON body and forwards the Supabase bearer token', async () => {
    let captured;
    const proxy = createCloudflareTryonProxy({
      workerUrl: 'https://tryon.example.test/v1/tryon/render',
      proxySecret: 'proxy-secret',
      fetchImpl: async (url, options) => {
        captured = { url, options };
        return Response.json({
          success: true,
          resultUrl: 'https://tryon.example.test/v1/tryon/results/private/m_h1_sh1_wt1_b1/hash.webp',
          cacheHit: true,
          telemetry: { cacheHit: true },
        });
      },
    });

    const result = await proxy(
      {
        mannequinBucketId: 'm_h1_sh1_wt1_b1',
        photoProcessingConsent: true,
        garments: [{ id: 'pants', slot: 'bottom', imageUri: 'https://images.example.com/pants.png' }],
      },
      {
        authorization: 'Bearer user-jwt',
        idempotencyKey: 'f74e1265-4e31-4f4e-9db3-9bc5a995e72f',
      },
    );

    const body = captured.options.body;
    const headers = captured.options.headers;
    const expected = createHmac('sha256', 'proxy-secret')
      .update(`${headers['X-API-Timestamp']}.${headers['X-API-Nonce']}.`)
      .update(body)
      .digest('hex');
    expect(captured.url).toBe('https://tryon.example.test/v1/tryon/render');
    expect(headers.Authorization).toBe('Bearer user-jwt');
    expect(headers['X-API-Signature']).toBe(expected);
    expect(JSON.parse(body)).toMatchObject({
      requestId: 'f74e1265-4e31-4f4e-9db3-9bc5a995e72f',
      mannequinBucketId: 'm_h1_sh1_wt1_b1',
      garments: [{ id: 'pants', category: 'bottoms', source: 'user', garmentPhotoType: 'flat-lay' }],
    });
    expect(result.cacheHit).toBe(true);
  });

  test('maps BodySpec3D and only forwards the minimal garment contract', () => {
    expect(
      makeWorkerPayload(
        {
          mannequinSpec: { version: '3d_v1', mannequinBucketId: 'f_h1_sh1_wt1_b1' },
          garments: [
            {
              id: 'outerwear',
              slot: 'layer',
              imageUri: 'https://images.example.com/cardigan.png',
              privateNote: 'must not cross the proxy boundary',
            },
          ],
        },
        {},
      ),
    ).toMatchObject({
      mannequinBucketId: 'f_h1_sh1_wt1_b1',
      garments: [{ id: 'outerwear', category: 'tops', imageUrl: 'https://images.example.com/cardigan.png' }],
    });
    expect(
      makeWorkerPayload(
        { mannequinBucketId: 'm_h1_sh1_wt1_b1', garments: [] },
        {},
      ).garments,
    ).toEqual([]);
  });

  test('fails closed when Worker configuration is absent', async () => {
    const proxy = createCloudflareTryonProxy({ workerUrl: '', proxySecret: '' });
    await expect(proxy({}, { authorization: 'Bearer token' })).rejects.toMatchObject({
      statusCode: 503,
      code: 'TRYON_PROVIDER_UNAVAILABLE',
    });
  });
});
