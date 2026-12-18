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
          mannequinSpec: { version: '3d_v1', mannequinBucketId: 'm_h1_sh1_wt1_b1' },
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
      mannequinBucketId: 'm_h1_sh1_wt1_b1',
      garments: [{ id: 'outerwear', category: 'layer', imageUrl: 'https://images.example.com/cardigan.png' }],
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

test('forwards all 4 slots (top, bottom, layer, shoes) without dropping top or shoes', () => {
  const slots = ['top','bottom','shoes','layer'];
  const payload = makeWorkerPayload({ garments: slots.map(slot => ({ slot, id: slot, imageUri: 'https://images.example.com/item.png' })) });
  expect(payload.numTimesteps).toBe(4);
  expect(payload.garments.map(g => [g.id, g.category])).toEqual([
    ['top', 'tops'],
    ['bottom', 'bottoms'],
    ['shoes', 'shoes'],
    ['layer', 'layer'],
  ]);
});

test('canonicalizes base URLs, resolves views and preserves 429 reason codes', async () => {
  const bucket = 'm_h0_sh1_wt1_b1';
  const proxy = createCloudflareTryonProxy({
    workerUrl:'https://tryon.example.test', proxySecret:'proxy-secret',
    fetchImpl: async (url, {body}) => {
      if (url.endsWith('/v1/mannequin/resolve')) {
        expect(JSON.parse(body)).toEqual({mannequinBucketId:bucket});
        return Response.json({mannequinBucketId:bucket, frontUrl:'f', left34Url:'l', right34Url:'r'});
      }
      return Response.json({code:'DAILY_QUOTA_EXCEEDED'}, {status:429});
    },
  });
  const context = {authorization:'Bearer user'};
  expect((await proxy({ mannequinBucketId:bucket, privateNote:'unused' }, {...context, action:'resolve'})).frontUrl).toBe('f');
  await expect(proxy({},context)).rejects.toMatchObject({statusCode:429,code:'DAILY_QUOTA_EXCEEDED'});
});

test('makeWorkerPayload forwards optional angle, fitIntent, and tuckPolicy', () => {
  const payload = makeWorkerPayload({
    mannequinBucketId: 'm_h2_sh2_wt2_b3',
    photoProcessingConsent: true,
    angle: 'side',
    fitIntent: 'slim',
    tuckPolicy: 'tucked',
    garments: [{ id: 'pants', slot: 'bottom', imageUri: 'https://images.example.com/pants.png' }],
  });
  expect(payload).toMatchObject({
    angle: 'side',
    fitIntent: 'slim',
    tuckPolicy: 'tucked',
  });
});
